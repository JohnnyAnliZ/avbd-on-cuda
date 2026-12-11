#include <PhysicsSystem.hpp>
#include <CudaHelpers.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <cuda/atomic>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>



constexpr int BLOCK = MORTON_BLOCK_SIZE;//threads per block

struct MergeMortonBounds {
    __device__ AABB operator()(const AABB& a, const AABB& b) const {
        AABB result;
        result.min = vec3{
            fminf(a.min.x, b.min.x), fminf(a.min.y, b.min.y), fminf(a.min.z, b.min.z)
        };
        result.max = vec3{
            fmaxf(a.max.x, b.max.x), fmaxf(a.max.y, b.max.y), fmaxf(a.max.z, b.max.z)
        };
        return result;
    }
};

using MortonBlockReduce = cub::BlockReduce<AABB, BLOCK>;

__global__ void poses_to_AABBs(
    const RigidBody* bodies, AABB* aabb_output, uint32_t count, AABB* partials
) {
    __shared__ MortonBlockReduce::TempStorage temp;

    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    AABB bounds;

    if (i < count) {
        const RigidBody& body = bodies[i];
        const mat4 r = mat4::rotate(body.orientation);
        const vec3& h = body.halfExtents;
        const vec3& p = body.position;

        const vec3 e{
            fabsf(r[0])*h.x + fabsf(r[4])*h.y + fabsf(r[8])*h.z,
            fabsf(r[1])*h.x + fabsf(r[5])*h.y + fabsf(r[9])*h.z,
            fabsf(r[2])*h.x + fabsf(r[6])*h.y + fabsf(r[10])*h.z,
        };

        aabb_output[i].min = p - e;
        aabb_output[i].max = p + e;
        bounds.min = p;
        bounds.max = p;
    }

    // The partial buffer is optional for the whole launch.
    if (partials != nullptr) {
        const auto result = MortonBlockReduce(temp).Reduce(bounds, MergeMortonBounds{});
        if (threadIdx.x == 0) partials[blockIdx.x] = result;
    }
}

__global__ void finish_morton_bounds(
    const AABB* partials, uint32_t count, AABB* output
) {
    __shared__ MortonBlockReduce::TempStorage temp;

    AABB bounds;
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        bounds = MergeMortonBounds{}(bounds, partials[i]);
    }

    const auto result = MortonBlockReduce(temp).Reduce(bounds, MergeMortonBounds{});
    if (threadIdx.x == 0) *output = result;
}

__device__ uint32_t quantize_axis(float center, float lo, float hi) {
    const float u = hi > lo ? (center - lo) / (hi - lo) : 0.5f;
    const float clamped = fminf(1.0f, fmaxf(0.0f, u));
    const uint32_t q = static_cast<uint32_t>(clamped * 1024.0f);
    return q < 1024u ? q : 1023u;
}

//taken from https://developer.nvidia.com/blog/thinking-parallel-part-iii-tree-construction-gpu/

__device__ uint32_t expandBits( uint32_t v)
{
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

__global__ void compute_morton_keys(const AABB *aabbs, uint64_t *morton_keys_output,
                                    uint32_t count, const AABB *bounds,
                                    uint32_t last_body = UINT32_MAX) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    if (i == last_body) {
        // Ordinary Morton codes use 30 bits above the 32-bit body ID.
        // The reserved high bit makes this body the root's lone right leaf.
        morton_keys_output[i] = (uint64_t{1} << 63) | i;
        return;
    }

    const AABB &aabb = aabbs[i];
    const AABB &mortonBounds = *bounds;

    vec3 center = 0.5f * (aabb.min + aabb.max);

    // quantize it
    const uint32_t x = quantize_axis(center.x, mortonBounds.min.x, mortonBounds.max.x);
    const uint32_t y = quantize_axis(center.y, mortonBounds.min.y, mortonBounds.max.y);
    const uint32_t z = quantize_axis(center.z, mortonBounds.min.z, mortonBounds.max.z);

    uint32_t xx = expandBits((unsigned int)x);
    uint32_t yy = expandBits((unsigned int)y);
    uint32_t zz = expandBits((unsigned int)z);
    uint32_t morton = xx * 4 | yy * 2 | zz;

    morton_keys_output[i] = (static_cast<uint64_t>(morton) << 32) | i;
}

//given two indices into the (morton code + id) keys, find the number of bits in the common prefix they share
__device__ int common_prefix(const uint64_t* keys, int n, int i, int j) {
    if (j < 0 || j >= n) return -1;
    if (i == j) return 64;
    return __clzll(keys[i] ^ keys[j]);
}

//from Karras' https://developer.nvidia.com/blog/thinking-parallel-part-iii-tree-construction-gpu/
__global__ void generateHierarchy(const uint64_t* sorted_keys, BVHNode* nodes, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;

    const int prev = common_prefix(sorted_keys, n, i, i - 1);
    const int next = common_prefix(sorted_keys, n, i, i + 1);
    const int dir = next > prev ? 1 : -1;
    const int cutoff = prev < next ? prev : next;

    // Find the furthest leaf in dir that shares more than cutoff bits.
    int lo = 1;
    int hi = dir > 0 ? n - 1 - i : i;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (common_prefix(sorted_keys, n, i, i + dir * mid) > cutoff)
            lo = mid;
        else
            hi = mid - 1;
    }

    const int end = i + dir * lo;
    const int first = i < end ? i : end;
    const int last = i > end ? i : end;
    const int prefix = common_prefix(sorted_keys, n, first, last);

    // Find the last leaf on the left side of the first differing bit.
    lo = first;
    hi = last - 1;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (common_prefix(sorted_keys, n, first, mid) > prefix)
            lo = mid;
        else
            hi = mid - 1;
    }

    const int split = lo;
    const int leafBase = n - 1;// leaves are stored at n - 1 + i
    const int left  = split == first ? leafBase + split : split;
    const int right = split + 1 == last ? leafBase + split + 1 : split + 1;

    nodes[i].left = left;
    nodes[i].right = right;
    nodes[i].rightmostLeaf = last;
    nodes[left].parent = i;
    nodes[right].parent = i;
    if (i == 0) nodes[0].parent = -1;
}

__global__ void fill_bounds(const uint64_t* keys, const AABB* aabbs,
                            BVHNode* nodes, int* arrivals, int n) {
    const int leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= n) return;

    const int node = n - 1 + leaf;
    const uint32_t bodyId = static_cast<uint32_t>(keys[leaf]);
    nodes[node].bounds = aabbs[bodyId];
    nodes[node].left = nodes[node].right = -1;
    nodes[node].rightmostLeaf = leaf;

    if (n == 1) {
        nodes[0].parent = -1;
        return;
    }

    for (int p = nodes[node].parent; p != -1; p = nodes[p].parent) {
        cuda::atomic_ref<int, cuda::thread_scope_device> count(arrivals[p]);
        if (count.fetch_add(1, cuda::std::memory_order_acq_rel) == 0)
            return;

        const AABB& a = nodes[nodes[p].left].bounds;
        const AABB& b = nodes[nodes[p].right].bounds;
        nodes[p].bounds.min = vec3{
            fminf(a.min.x, b.min.x), fminf(a.min.y, b.min.y), fminf(a.min.z, b.min.z)
        };
        nodes[p].bounds.max = vec3{
            fmaxf(a.max.x, b.max.x), fmaxf(a.max.y, b.max.y), fmaxf(a.max.z, b.max.z)
        };
    }
}

__device__ bool checkOverlap(const AABB& a, const AABB& b) {
    return a.min.x <= b.max.x && a.max.x >= b.min.x
        && a.min.y <= b.max.y && a.max.y >= b.min.y
        && a.min.z <= b.max.z && a.max.z >= b.min.z;
}

__device__ void traverseIterative(
    CollisionPair* pairs,
    uint64_t* pairCount,
    const uint64_t pairCapacity,
    const BVHNode* nodes,
    const uint64_t* sortedKeys,
    int queryLeaf,
    int leafBase
) {
    const AABB& query = nodes[leafBase + queryLeaf].bounds;
    const uint32_t queryBody = static_cast<uint32_t>(sortedKeys[queryLeaf]);

    // With unique 64-bit keys, each split consumes at least one bit.
    int stack[65];
    int top = 0;
    stack[top++] = 0; // Root node.

    while (top > 0) {
        const int nodeIndex = stack[--top];
        const BVHNode& node = nodes[nodeIndex];

        // This subtree can only report self-pairs or pairs owned by earlier leaves.
        if (node.rightmostLeaf <= queryLeaf || !checkOverlap(query, node.bounds)) continue;

        if (nodeIndex >= leafBase) {
            const int otherLeaf = nodeIndex - leafBase;

            const uint32_t otherBody =
                static_cast<uint32_t>(sortedKeys[otherLeaf]);

            cuda::atomic_ref<uint64_t, cuda::thread_scope_device> counter(*pairCount);
            const uint64_t slot = counter.fetch_add(1, cuda::std::memory_order_relaxed);
            if (slot < pairCapacity) {
                pairs[slot] = {queryBody, otherBody};
            }
        } else {
            stack[top++] = node.right;
            stack[top++] = node.left;
        }
    }
}

__global__ void findPotentialCollisions(
    CollisionPair* pairs,
    uint64_t* pairCount,
    const uint64_t pairCapacity,
    const BVHNode* nodes,
    const uint64_t* sortedKeys,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || n < 2) return;

    traverseIterative(pairs, pairCount, pairCapacity,
                      nodes, sortedKeys, idx, n - 1);
}

static __device__ SATBox sat_box(const RigidBody& body) {
    const mat4 r = mat4::rotate(body.orientation);

    return SATBox{
        {
            vec3{r[0], r[1], r[2]},
            vec3{r[4], r[5], r[6]},
            vec3{r[8], r[9], r[10]},
        },
        {body.halfExtents.x, body.halfExtents.y, body.halfExtents.z},
    };
}

static __device__ float projected_radius(const SATBox& box, const vec3& axis) {
    return box.half[0] * fabsf(dot(box.axes[0], axis))
         + box.half[1] * fabsf(dot(box.axes[1], axis))
         + box.half[2] * fabsf(dot(box.axes[2], axis));
}

// Returns false if this axis separates the two boxes.
static __device__ bool sat_test_axis(
    const SATBox& a, const SATBox& b, const vec3& centerDelta,
    vec3 axis, int axisA, int axisB, SATResult& best
) {
    const float lengthSquared = dot(axis, axis);
    if (lengthSquared < 1e-12f) return true; // Parallel edge axes.

    // Compare depths along unit axes so all 15 tests use the same units.
    axis *= rsqrtf(lengthSquared);

    const float separation = dot(centerDelta, axis);
    const float depth = projected_radius(a, axis)
                      + projected_radius(b, axis)
                      - fabsf(separation);

    if (depth < 0.0f) return false;

    if (depth < best.depth) {
        if (separation < 0.0f) axis *= -1.0f;
        best.normal = axis;
        best.depth = depth;
        best.axisA = axisA;
        best.axisB = axisB;
    }
    return true;
}

static __device__ SATResult test_box_pair(
    const RigidBody& bodyA, const RigidBody& bodyB
) {
    const SATResult miss{false, vec3{0.0f, 0.0f, 0.0f}, 0.0f, -1, -1};
    if (bodyA.inverseMass == 0.0f && bodyB.inverseMass == 0.0f) {
        return miss;
    }

    const SATBox a = sat_box(bodyA);
    const SATBox b = sat_box(bodyB);
    const vec3 centerDelta{
        bodyB.position.x - bodyA.position.x,
        bodyB.position.y - bodyA.position.y,
        bodyB.position.z - bodyA.position.z,
    };

    SATResult best{true, vec3{0.0f, 0.0f, 0.0f}, INFINITY, -1, -1};

    // Six face-normal axes.
    for (int k = 0; k < 3; ++k) {
        if (!sat_test_axis(a, b, centerDelta, a.axes[k], k, -1, best))
            return miss;
        if (!sat_test_axis(a, b, centerDelta, b.axes[k], -1, k, best))
            return miss;
    }

    // Nine edge-cross-edge axes.
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!sat_test_axis(a, b, centerDelta,
                               cross(a.axes[i], b.axes[j]), i, j, best))
                return miss;
        }
    }

    return best;
}

__global__ void narrow_phase(
    const RigidBody* bodies,
    const CollisionPair* pairs,
    unsigned long long pairCount,
    SATResult* results
) {
    const auto i = static_cast<unsigned long long>(blockIdx.x)
                 * blockDim.x + threadIdx.x;
    if (i >= pairCount) return;

    const CollisionPair pair = pairs[i];
    results[i] = test_box_pair(bodies[pair.first], bodies[pair.second]);
}

__device__ float clamp_range(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ ContactBox contact_box(const RigidBody& body) {
    const mat4 r = mat4::rotate(body.orientation);
    return ContactBox{
        body.position,
        {
            vec3{r[0], r[1], r[2]},
            vec3{r[4], r[5], r[6]},
            vec3{r[8], r[9], r[10]}
        },
        {body.halfExtents.x, body.halfExtents.y, body.halfExtents.z}
    };
}

__device__ vec3 local_anchor(const ContactBox& box, const vec3& world) {
    const vec3 offset = world - box.center;
    return vec3{
        dot(offset, box.axis[0]),
        dot(offset, box.axis[1]),
        dot(offset, box.axis[2])
    };
}

// Keep points satisfying dot(point - origin, axis) <= limit.
__device__ int clip_polygon(
    const vec3* input, int count, vec3* output,
    const vec3& origin, const vec3& axis, float limit
) {
    if (count == 0) return 0;

    int written = 0;
    vec3 prev = input[count - 1];
    float prev_dist = dot(prev - origin, axis) - limit;

    for (int i = 0; i < count; ++i) {
        const vec3 curr = input[i];
        const float curr_dist = dot(curr - origin, axis) - limit;

        if ((prev_dist < 0.0f && curr_dist > 0.0f) ||
            (prev_dist > 0.0f && curr_dist < 0.0f)) {
            const float t = prev_dist / (prev_dist - curr_dist);
            output[written++] = prev + t * (curr - prev);
        }
        if (curr_dist <= 0.0f) {
            output[written++] = curr;
        }

        prev = curr;
        prev_dist = curr_dist;
    }

    return written;
}

__device__ void build_face_contacts(
    const ContactBox& a, const ContactBox& b, const SATResult& sat,
    ContactManifold& out
) {
    const bool reference_is_a = sat.axisA >= 0;
    const ContactBox& ref = reference_is_a ? a : b;
    const ContactBox& inc = reference_is_a ? b : a;
    const int face = reference_is_a ? sat.axisA : sat.axisB;
    const vec3 n = reference_is_a ? sat.normal : -1.0f * sat.normal;

    const float ref_sign = dot(ref.axis[face], n) >= 0.0f ? 1.0f : -1.0f;
    const vec3 ref_center = ref.center + (ref_sign * ref.half[face]) * ref.axis[face];

    // Choose the incident face whose outward normal most opposes n.
    int inc_face = 0;
    float alignment = dot(inc.axis[0], n);
    for (int k = 1; k < 3; ++k) {
        const float d = dot(inc.axis[k], n);
        if (fabsf(d) > fabsf(alignment)) {
            inc_face = k;
            alignment = d;
        }
    }

    //polygon starts with the 4 corners of the incident face as rectangle
    const float inc_sign = alignment >= 0.0f ? -1.0f : 1.0f;
    const vec3 c = inc.center + (inc_sign * inc.half[inc_face]) * inc.axis[inc_face];
    const int iu = (inc_face + 1) % 3;
    const int iv = (inc_face + 2) % 3;
    const vec3 u = inc.half[iu] * inc.axis[iu];
    const vec3 v = inc.half[iv] * inc.axis[iv];

    vec3 polygon[8] = {c - u - v, c + u - v, c + u + v, c - u + v};
    vec3 scratch[8];

    const int ru = (face + 1) % 3;
    const int rv = (face + 2) % 3;
    int count = clip_polygon(polygon, 4, scratch, ref_center, ref.axis[ru], ref.half[ru]);
    count = clip_polygon(scratch, count, polygon, ref_center, -1.0f * ref.axis[ru], ref.half[ru]);
    count = clip_polygon(polygon, count, scratch, ref_center, ref.axis[rv], ref.half[rv]);
    count = clip_polygon(scratch, count, polygon, ref_center, -1.0f * ref.axis[rv], ref.half[rv]);

    for (int i = 0; i < count; ++i) {
        const vec3 p_inc = polygon[i];
        const float gap = dot(p_inc - ref_center, n);
        if (gap > 0.0f) continue;

        const vec3 p_ref = p_inc - gap * n;
        const vec3& p_a = reference_is_a ? p_ref : p_inc;
        const vec3& p_b = reference_is_a ? p_inc : p_ref;

        out.contacts[out.count++] = Contact{
            local_anchor(a, p_a),
            local_anchor(b, p_b),
            0.0f
        };
    }
}

__device__ vec3 support_edge_center(
    const ContactBox& box, int edge_axis, const vec3& direction
) {
    vec3 center = box.center;
    for (int k = 0; k < 3; ++k) {
        if (k == edge_axis) continue;
        const float sign = dot(box.axis[k], direction) >= 0.0f ? 1.0f : -1.0f;
        center += (sign * box.half[k]) * box.axis[k];
    }
    return center;
}

__device__ void build_edge_contact(
    const ContactBox& a, const ContactBox& b, const SATResult& sat,
    ContactManifold& out
) {
    const vec3 ca = support_edge_center(a, sat.axisA, sat.normal);
    const vec3 cb = support_edge_center(b, sat.axisB, -1.0f * sat.normal);
    const vec3& u = a.axis[sat.axisA];
    const vec3& v = b.axis[sat.axisB];
    const float ha = a.half[sat.axisA];
    const float hb = b.half[sat.axisB];

    // Minimize |ca + s*u - (cb + t*v)|² over the two finite edges.
    const vec3 w = ca - cb;
    const float uv = dot(u, v);
    const float uw = dot(u, w);
    const float vw = dot(v, w);
    const float denom = 1.0f - uv * uv;

    float s = denom > 1e-7f
        ? clamp_range((uv * vw - uw) / denom, -ha, ha)
        : 0.0f;
    const float t = clamp_range(vw + uv * s, -hb, hb);
    s = clamp_range(uv * t - uw, -ha, ha);

    out.contacts[0] = Contact{
        local_anchor(a, ca + s * u),
        local_anchor(b, cb + t * v),
        0.0f
    };
    out.count = 1;
}

__global__ void build_contact_manifolds(
    const RigidBody* bodies,
    const CollisionPair* pairs,
    const SATResult* sat_results,
    ContactManifold* manifolds,
    uint64_t pair_count
) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pair_count) return;

    ContactManifold& out = manifolds[i];
    out.count = 0;

    const SATResult& sat = sat_results[i];
    if (!sat.hit) return;

    const CollisionPair& pair = pairs[i];
    const ContactBox a = contact_box(bodies[pair.first]);
    const ContactBox b = contact_box(bodies[pair.second]);
    out.normal = sat.normal;

    if (sat.axisA >= 0 && sat.axisB >= 0) {
        build_edge_contact(a, b, sat, out);
    } else {
        build_face_contacts(a, b, sat, out);
    }
}

__global__ void build_render_transforms(
    const RigidBody* bodies,
    const mat4* BODY_FROM_LOCALS,
    const mat4* BODY_FROM_LOCAL_NORMALS,
    mat4 CLIP_FROM_WORLD,
    Transform* output,
    uint32_t body_count
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= body_count) return;

    const mat4 rotation = mat4::rotate(bodies[i].orientation);
    const mat4 translation = mat4::translate(bodies[i].position);
    const mat4 world_from_body = translation * rotation;
    const mat4 world_from_local = world_from_body * BODY_FROM_LOCALS[i];

    output[i].WORLD_FROM_LOCAL = world_from_local;
    output[i].CLIP_FROM_LOCAL = CLIP_FROM_WORLD * world_from_local;
    output[i].WORLD_FROM_LOCAL_NORMAL = rotation * BODY_FROM_LOCAL_NORMALS[i];

    // const mat4& clip = output[i].CLIP_FROM_LOCAL;
    // printf("body %u world=(%g,%g,%g) clip=(%g,%g,%g,%g)\n",
    //    i,
    //    world_from_local[12], world_from_local[13], world_from_local[14],
    //    clip[12], clip[13], clip[14], clip[15]);
}



// Device-only math for the contact solver. RigidBody retains the renderer's
// existing host/device storage layout.
namespace avbd_step {


__device__ inline quat apply_rotation(const quat& q, const vec3& delta) {
    const float angle = sqrtf(dot(delta, delta));
    const float half_angle = 0.5f * angle;
    const float scale = angle > 1.0e-6f ? sinf(half_angle) / angle : 0.5f;
    const vec3 v = scale * delta;
    const quat updated = quat{v.x, v.y, v.z, cosf(half_angle)} * q;
    const float inv_length = rsqrtf(
        updated.x * updated.x + updated.y * updated.y +
        updated.z * updated.z + updated.w * updated.w);
    return quat{inv_length * updated.x, inv_length * updated.y,
                inv_length * updated.z, inv_length * updated.w};
}

__device__ inline vec3 rotation_difference(const quat& current, const quat& target) {
    quat q = current * conjugate(target);
    if (q.w < 0.0f) q = quat{-q.x, -q.y, -q.z, -q.w};
    const vec3 v{q.x, q.y, q.z};
    const float sine = sqrtf(dot(v, v));
    const float scale = sine > 1.0e-6f ? 2.0f * atan2f(sine, q.w) / sine : 2.0f;
    return scale * v;
}

// Solve a symmetric positive definite 6x6 body block by Cholesky.
__device__ inline bool factor_and_solve(float (&h)[6][6], float (&rhs)[6]) {
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col <= row; ++col) {
            float value = h[row][col];
            for (int k = 0; k < col; ++k) value -= h[row][k] * h[col][k];
            if (row == col) {
                if (!(value > 0.0f) || !isfinite(value)) return false;
                h[row][col] = sqrtf(value);
            } else {
                h[row][col] = value / h[col][col];
            }
        }
        for (int k = 0; k < row; ++k) rhs[row] -= h[row][k] * rhs[k];
        rhs[row] /= h[row][row];
    }
    for (int row = 5; row >= 0; --row) {
        for (int k = row+1; k < 6; ++k) rhs[row] -= h[k][row] * rhs[k];
        rhs[row] /= h[row][row];
        if (!isfinite(rhs[row])) return false;
    }
    return true;
}

__global__ void apply_impulse(RigidBody* bodies, PhysicsInput input) {
    RigidBody& body = bodies[input.selectedBody];
    if (body.inverseMass > 0.0f) {
        body.linearVelocity += body.inverseMass * input.impulse;
    }
}

__global__ void predict_poses(RigidBody* bodies, AVBDStepBody* states, int count,
                              float dt) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    RigidBody& body = bodies[i];
    AVBDStepBody& state = states[i];
    state.previous = {body.position, body.orientation};
    state.predicted = state.previous;
    if (body.inverseMass <= 0.0f) return;

    vec3 velocity = body.linearVelocity;
    velocity.z -= 9.81f*dt; // Blender scenes are Z-up.
    state.predicted.position = state.previous.position + dt * velocity;
    state.predicted.orientation = apply_rotation(state.previous.orientation,
                                                 dt * body.angularVelocity);
    body.position = state.predicted.position;
    body.orientation = state.predicted.orientation;
}

__global__ void update_velocities(RigidBody* bodies, const AVBDStepBody* states,
                                  int count, float dt) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count || bodies[i].inverseMass <= 0.0f) return;
    RigidBody& body = bodies[i];
    const AVBDStepPose previous = states[i].previous;
    const float inverse_dt = 1.0f / dt;

    body.linearVelocity = inverse_dt * (body.position - previous.position);
    body.angularVelocity = inverse_dt
        * rotation_difference(body.orientation, previous.orientation);
}


__device__ inline float contact_stiffness(
    const RigidBody& a, const RigidBody& b, float dt, uint32_t point_count
) {
    // Scale by the translational reduced mass and divide across the manifold.
    return 4.0f / ((a.inverseMass + b.inverseMass) * dt * dt * point_count);
}

__device__ inline float contact_gap(
    const RigidBody& a, const RigidBody& b, vec3 ra, vec3 rb, vec3 normal
) {
    return dot((b.position - a.position) + (rb - ra), normal);
}

__device__ inline void solve_body(RigidBody* bodies, const AVBDStepBody* states,
                                  const CollisionPair* pairs,
                                  const ContactManifold* manifolds,
                                  const uint64_t* offsets, const uint64_t* incident,
                                  uint32_t i, float dt) {
    RigidBody& body = bodies[i];
    const AVBDStepPose predicted = states[i].predicted;
    const float inv_dt_sq = 1.0f / (dt*dt);
    const float position_weight = inv_dt_sq / body.inverseMass;
    const vec3 translation_error = body.position - predicted.position;
    const quat orientation = body.orientation;
    const vec3 angular_error = rotation_difference(orientation, predicted.orientation);
    float h[6][6]{};
    float rhs[6] = {-position_weight*translation_error.x, -position_weight*translation_error.y,
                    -position_weight*translation_error.z, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 3; ++k) h[k][k] = position_weight;

    const vec3 world_axes[] = {
        rotate(orientation, vec3{1, 0, 0}),
        rotate(orientation, vec3{0, 1, 0}),
        rotate(orientation, vec3{0, 0, 1}),
    };
    const float inverse_inertia[] = {body.inverseInertia.x, body.inverseInertia.y,
                                     body.inverseInertia.z};
    for (int k = 0; k < 3; ++k) {
        const vec3 axis = world_axes[k];
        const float a[] = {axis.x, axis.y, axis.z};
        const float weight = inv_dt_sq / inverse_inertia[k];
        const float error = dot(axis, angular_error);
        for (int row = 0; row < 3; ++row) {
            rhs[row+3] -= weight*a[row]*error;
            for (int col = 0; col <= row; ++col) {
                h[row+3][col+3] += weight*a[row]*a[col];
            }
        }
    }

    for (uint64_t entry = offsets[i]; entry < offsets[i + 1]; ++entry) {
        const uint64_t pair_index = incident[entry];
        const CollisionPair pair = pairs[pair_index];
        const RigidBody& a = bodies[pair.first];
        const RigidBody& b = bodies[pair.second];
        const ContactManifold& manifold = manifolds[pair_index];
        const vec3 normal = manifold.normal;
        const bool is_a = i == pair.first;
        const vec3 direction = is_a ? -1.0f * normal : normal;
        const float k = contact_stiffness(a, b, dt, manifold.count);

        for (uint32_t point = 0; point < manifold.count; ++point) {
            const Contact& contact = manifold.contacts[point];
            const vec3 ra = rotate(a.orientation, contact.localA);
            const vec3 rb = rotate(b.orientation, contact.localB);
            const float gap = contact_gap(a, b, ra, rb, normal);
            const float force = contact.lambda - k * gap;
            if (force <= 0.0f) continue;

            const vec3 angular = cross(is_a ? ra : rb, direction);
            const float j[] = {direction.x, direction.y, direction.z,
                               angular.x, angular.y, angular.z};
            for (int row = 0; row < 6; ++row) {
                rhs[row] += j[row] * force;
                for (int col = 0; col <= row; ++col) {
                    h[row][col] += k * j[row] * j[col];
                }
            }
        }
    }

    if (factor_and_solve(h, rhs)) {
        body.position += vec3{rhs[0], rhs[1], rhs[2]};
        body.orientation = apply_rotation(orientation, {rhs[3], rhs[4], rhs[5]});
    }
}



template<bool CountContacts>
__global__ void mark_active_endpoints(
    const RigidBody* bodies, const CollisionPair* pairs,
    const ContactManifold* manifolds, uint8_t* masks, uint64_t count
) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const CollisionPair pair = pairs[i];
    const uint32_t count_points = manifolds[i].count;
    const uint8_t endpoints = count_points == 0 ? 0 : uint8_t(
        (bodies[pair.first].inverseMass > 0.0f ? 1 : 0) |
        (bodies[pair.second].inverseMass > 0.0f ? 2 : 0));
    masks[i] = CountContacts ? uint8_t(endpoints | (count_points << 2)) : endpoints;
}

__global__ void solve_color(
    RigidBody* bodies, const AVBDStepBody* states,
    const CollisionPair* pairs, const ContactManifold* manifolds,
    const uint64_t* offsets, const uint64_t* incident,
    const uint32_t* color_bodies, uint32_t count, float dt
) {
    const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= count) return;
    const uint32_t body = color_bodies[lane];
    if (bodies[body].inverseMass <= 0.0f) return;
    solve_body(bodies, states, pairs, manifolds, offsets, incident, body, dt);
}

__global__ void update_contact_forces(
    const RigidBody* bodies, const CollisionPair* pairs,
    ContactManifold* manifolds, uint64_t count, float dt
) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    ContactManifold& manifold = manifolds[i];
    if (manifold.count == 0) return;

    const CollisionPair pair = pairs[i];
    const RigidBody& a = bodies[pair.first];
    const RigidBody& b = bodies[pair.second];
    const quat qa = a.orientation;
    const quat qb = b.orientation;
    const vec3 normal = manifold.normal;
    const float k = contact_stiffness(a, b, dt, manifold.count);
    for (uint32_t point = 0; point < manifold.count; ++point) {
        Contact& contact = manifold.contacts[point];
        const vec3 ra = rotate(qa, contact.localA);
        const vec3 rb = rotate(qb, contact.localB);
        const float gap = contact_gap(a, b, ra, rb, normal);
        contact.lambda = fmaxf(0.0f, contact.lambda - k * gap);
    }
}

__device__ vec3 apply_inverse_inertia(const RigidBody& body, vec3 torque) {
    if (body.inverseMass <= 0.0f) return {0, 0, 0};
    const vec3 local = rotate(conjugate(body.orientation), torque);
    return rotate(body.orientation, vec3{body.inverseInertia.x * local.x,
        body.inverseInertia.y * local.y, body.inverseInertia.z * local.z});
}

__device__ vec3 point_velocity(const RigidBody& body, vec3 offset) {
    if (body.inverseMass <= 0.0f) return {0, 0, 0};
    return body.linearVelocity + cross(body.angularVelocity, offset);
}

__global__ void solve_friction_color(
    RigidBody* bodies, const CollisionPair* pairs, const ContactManifold* manifolds,
    const uint64_t* color_pairs, vec2 (*impulses)[ContactManifold::max_points],
    uint64_t first, uint64_t count,
    float friction_dt
) {
    const uint64_t lane = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= count) return;
    const uint64_t slot = first + lane;
    const uint64_t pair_index = color_pairs[slot];
    const CollisionPair pair = pairs[pair_index];
    RigidBody& a = bodies[pair.first];
    RigidBody& b = bodies[pair.second];
    const ContactManifold& manifold = manifolds[pair_index];
    const vec3 normal = manifold.normal;
    const vec3 axis = fabsf(normal.x) < 0.707107f ? vec3{1, 0, 0} : vec3{0, 1, 0};
    const vec3 perpendicular = cross(normal, axis);
    const vec3 u = rsqrtf(dot(perpendicular, perpendicular)) * perpendicular;
    const vec3 v = cross(normal, u);
    const float inverse_mass = a.inverseMass + b.inverseMass;

    for (uint32_t p = 0; p < manifold.count; ++p) {
        const Contact& contact = manifold.contacts[p];
        const float limit = friction_dt * fmaxf(contact.lambda, 0.0f);
        if (!(limit > 0.0f)) continue;
        const vec3 ra = rotate(a.orientation, contact.localA);
        const vec3 rb = rotate(b.orientation, contact.localB);
        const vec3 relative = point_velocity(b, rb) - point_velocity(a, ra);

        // The two tangent rows of J M^-1 J^T use angular Jacobians r × t.
        const vec3 au = cross(ra, u), av = cross(ra, v);
        const vec3 bu = cross(rb, u), bv = cross(rb, v);
        const vec3 inverse_au = apply_inverse_inertia(a, au);
        const vec3 inverse_av = apply_inverse_inertia(a, av);
        const vec3 inverse_bu = apply_inverse_inertia(b, bu);
        const vec3 inverse_bv = apply_inverse_inertia(b, bv);
        const float kuu = inverse_mass + dot(au, inverse_au) + dot(bu, inverse_bu);
        const float kuv = dot(au, inverse_av) + dot(bu, inverse_bv);
        const float kvv = inverse_mass + dot(av, inverse_av) + dot(bv, inverse_bv);
        const float determinant = kuu * kvv - kuv * kuv;
        if (!(determinant > 0.0f) || !isfinite(determinant)) continue;

        const float rhs_u = -dot(relative, u);
        const float rhs_v = -dot(relative, v);
        vec2& accumulated = impulses[slot][p];
        float next_u = accumulated.x + (kvv * rhs_u - kuv * rhs_v) / determinant;
        float next_v = accumulated.y + (kuu * rhs_v - kuv * rhs_u) / determinant;
        const float length = hypotf(next_u, next_v);
        if (!isfinite(length)) continue;
        if (length > limit) {
            const float scale = limit / length;
            next_u *= scale;
            next_v *= scale;
        }
        const float du = next_u - accumulated.x;
        const float dv = next_v - accumulated.y;
        accumulated.x = next_u;
        accumulated.y = next_v;

        const vec3 impulse = du * u + dv * v;
        if (a.inverseMass > 0.0f) {
            a.linearVelocity += -a.inverseMass * impulse;
            a.angularVelocity += -du * inverse_au - dv * inverse_av;
        }
        if (b.inverseMass > 0.0f) {
            b.linearVelocity += b.inverseMass * impulse;
            b.angularVelocity += du * inverse_bu + dv * inverse_bv;
        }
    }
}

struct Schedule {
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> incident;
    std::vector<uint32_t> bodies;
    std::vector<uint32_t> color_offsets;
};

struct FrictionSchedule {
    std::vector<uint64_t> pairs;
    std::vector<uint64_t> offsets;
};

FrictionSchedule build_friction_schedule(
    uint32_t body_count, const std::vector<CollisionPair>& pairs,
    const std::vector<uint8_t>& masks
) {
    // Each word stores 64 occupied colors per body. Allocate more only if needed.
    std::vector<std::vector<uint64_t>> occupied(1, std::vector<uint64_t>(body_count));
    std::vector<std::vector<uint64_t>> colors;
    for (size_t i = 0; i < pairs.size(); ++i) {
        const uint8_t dynamic = masks[i];
        if (dynamic == 0) continue;
        const auto [a, b] = pairs[i];
        for (size_t word = 0; ; ++word) {
            if (word == occupied.size()) occupied.emplace_back(body_count);
            auto& entries = occupied[word];
            const uint64_t used = ((dynamic & 1) ? entries[a] : 0)
                | ((dynamic & 2) ? entries[b] : 0);
            if (~used == 0) continue;
            const int bit = std::countr_zero(~used);
            const uint64_t flag = uint64_t{1} << bit;
            if (dynamic & 1) entries[a] |= flag;
            if (dynamic & 2) entries[b] |= flag;
            const size_t color = 64 * word + bit;
            if (color >= colors.size()) colors.resize(color + 1);
            colors[color].push_back(i);
            break;
        }
    }

    FrictionSchedule result;
    result.offsets.reserve(colors.size() + 1);
    result.offsets.push_back(0);
    for (const auto& color : colors) result.offsets.push_back(result.offsets.back() + color.size());
    result.pairs.reserve(result.offsets.back());
    for (const auto& color : colors) result.pairs.insert(result.pairs.end(), color.begin(), color.end());
    return result;
}

using ProfileClock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

Schedule build_schedule(
    uint32_t body_count, const std::vector<CollisionPair>& pairs,
    const std::vector<uint8_t>& masks, PhysicsStepTimings* timings
) {
    Schedule result;
    result.offsets.resize(size_t(body_count) + 1);
    for (size_t i = 0; i < pairs.size(); ++i) {
        if (masks[i] & 1) ++result.offsets[pairs[i].first + 1];
        if (masks[i] & 2) ++result.offsets[pairs[i].second + 1];
    }
    std::partial_sum(result.offsets.begin(), result.offsets.end(),
                     result.offsets.begin());
    result.incident.resize(result.offsets.back());
    auto next = result.offsets;
    for (size_t i = 0; i < pairs.size(); ++i) {
        if (masks[i] & 1) result.incident[next[pairs[i].first]++] = i;
        if (masks[i] & 2) result.incident[next[pairs[i].second]++] = i;
    }

    // Greedy coloring in body-ID order. Static neighbors affect the solve
    // via the incident lists and impose no coloring dependency.
    const auto coloring_start = timings ? ProfileClock::now() : ProfileClock::time_point{};
    constexpr uint32_t unassigned = UINT32_MAX;
    std::vector<uint32_t> colors(body_count, unassigned);
    std::vector<uint32_t> last_used(body_count, unassigned);
    uint32_t color_count = 0;
    for (uint32_t body = 0; body < body_count; ++body) {
        for (uint64_t j = result.offsets[body]; j < result.offsets[body + 1]; ++j) {
            const uint64_t i = result.incident[j];
            if (masks[i] != 3) continue;
            const CollisionPair pair = pairs[i];
            const uint32_t neighbor = pair.first == body ? pair.second : pair.first;
            if (colors[neighbor] != unassigned) last_used[colors[neighbor]] = body;
        }
        uint32_t color = 0;
        while (last_used[color] == body) ++color;
        colors[body] = color;
        color_count = std::max(color_count, color + 1);
    }
    if (timings) timings->coloring_ms = Milliseconds(ProfileClock::now() - coloring_start).count();

    result.color_offsets.resize(size_t(color_count) + 1);
    for (uint32_t color : colors) ++result.color_offsets[color + 1];
    std::partial_sum(result.color_offsets.begin(), result.color_offsets.end(),
                     result.color_offsets.begin());
    result.bodies.resize(body_count);
    auto color_next = result.color_offsets;
    for (uint32_t body = 0; body < body_count; ++body) {
        result.bodies[color_next[colors[body]]++] = body;
    }
    return result;
}

} // namespace avbd_step

void PhysicsSystem::AVBD_step(PhysicsInput input, const mat4& CLIP_FROM_WORLD,
                             Transform* output, float dt, PhysicsStepTimings* timings,
                             bool count_contacts) {
    using avbd_step::ProfileClock;
    using avbd_step::Milliseconds;
    if (timings) *timings = {};
    if (bodyCount == 0) return;
    if (!(dt > 0.0f) || !std::isfinite(dt)) {
        throw std::invalid_argument("Physics timestep must be positive and finite");
    }
    if (timings) {
        if (!profileStart) checkCudaErrors(cudaEventCreate(&profileStart));
        if (!profileEnd) checkCudaErrors(cudaEventCreate(&profileEnd));
    }
    count_contacts = count_contacts && timings;
    const int n = static_cast<int>(bodyCount);
    const auto broad_start = timings ? ProfileClock::now() : ProfileClock::time_point{};

    uint32_t blocks_per_grid = (n - 1) / BLOCK + 1;

    if (input.selectedBody >= 0 && input.selectedBody < n) {
        avbd_step::apply_impulse<<<1, 1>>>(deviceBodies, input);
        checkCudaErrors(cudaGetLastError());
    }
    avbd_step::predict_poses<<<blocks_per_grid, BLOCK>>>(
        deviceBodies, deviceStepBodies, n, dt);
    checkCudaErrors(cudaGetLastError());



    //AABBs
    //	current poses -> object AABBs
    poses_to_AABBs<<<blocks_per_grid, BLOCK>>>(
        deviceBodies, deviceAABBs, n, devicePartialMortonBounds);
    checkCudaErrors(cudaGetLastError());


    //LBVH construction
    //	objects AABBs-> LBVH
    if (dynamicMortonBounds) {
        finish_morton_bounds<<<1, BLOCK>>>(
            devicePartialMortonBounds, blocks_per_grid, deviceMortonBounds);
        checkCudaErrors(cudaGetLastError());
    }
    compute_morton_keys<<<blocks_per_grid, BLOCK>>>(
        deviceAABBs, deviceMortonKeys, n, deviceMortonBounds, lastMortonBody);
    checkCudaErrors(cudaGetLastError());

    checkCudaErrors(cub::DeviceRadixSort::SortKeys(deviceSortTemp, sortTempBytes, deviceMortonKeys, deviceSortedMortonKeys, n)); // sort morton keys (id breaks ties)

    if(n > 1){
        uint32_t internal_blocks = (n - 1 - 1) / BLOCK + 1;//blocks needed to map internal nodes (n - 1)
        generateHierarchy<<<internal_blocks, BLOCK>>>(deviceSortedMortonKeys, nodes, n);
        checkCudaErrors(cudaGetLastError());

        //arrivals to zeros
        checkCudaErrors(cudaMemsetAsync(arrivals, 0, (n - 1) * sizeof(int)));
    }

    fill_bounds<<<blocks_per_grid, BLOCK>>>(deviceSortedMortonKeys, deviceAABBs, nodes, arrivals, n);
    checkCudaErrors(cudaGetLastError());

    uint64_t pairCount = 0;
    if (n > 1) {
        checkCudaErrors(cudaMemsetAsync(deviceCollisionCount_ptr, 0, sizeof(pairCount)));
        if (timings) checkCudaErrors(cudaEventRecord(profileStart));
        findPotentialCollisions<<<blocks_per_grid, BLOCK>>>(
            cp_list, deviceCollisionCount_ptr, maxCollisionCount, nodes,
            deviceSortedMortonKeys, n);
        checkCudaErrors(cudaGetLastError());
        if (timings) checkCudaErrors(cudaEventRecord(profileEnd));

        checkCudaErrors(cudaMemcpy(
            &pairCount, deviceCollisionCount_ptr, sizeof(pairCount),
            cudaMemcpyDeviceToHost));
    }

    const auto phase_start = timings ? ProfileClock::now() : ProfileClock::time_point{};
    if (timings) {
        timings->candidate_pairs = pairCount;
        timings->broad_phase_ms = Milliseconds(phase_start - broad_start).count();
        if (n > 1) {
            float traversal_ms = 0.0f;
            checkCudaErrors(cudaEventElapsedTime(&traversal_ms, profileStart, profileEnd));
            timings->traversal_ms = traversal_ms;
        }
    }
    if (pairCount > maxCollisionCount) {
        throw std::runtime_error("Broad-phase collision pair buffer overflow: "
            + std::to_string(pairCount) + " pairs exceed capacity " + std::to_string(maxCollisionCount));
    }
    avbd_step::FrictionSchedule friction_schedule;
    if (pairCount > 0) {
        const auto pairBlocks = static_cast<unsigned int>((pairCount - 1) / BLOCK + 1);

        narrow_phase<<<pairBlocks, BLOCK>>>(deviceBodies, cp_list, pairCount, deviceSATResults);
        checkCudaErrors(cudaGetLastError());
        build_contact_manifolds<<<pairBlocks, BLOCK>>>(
            deviceBodies, cp_list, deviceSATResults, deviceManifolds, pairCount);
        checkCudaErrors(cudaGetLastError());

        if (count_contacts) {
            avbd_step::mark_active_endpoints<true><<<pairBlocks, BLOCK>>>(
                deviceBodies, cp_list, deviceManifolds, deviceContactMasks, pairCount);
        } else {
            avbd_step::mark_active_endpoints<false><<<pairBlocks, BLOCK>>>(
                deviceBodies, cp_list, deviceManifolds, deviceContactMasks, pairCount);
        }
        checkCudaErrors(cudaGetLastError());

        std::vector<CollisionPair> host_pairs(static_cast<size_t>(pairCount));
        std::vector<uint8_t> host_masks(host_pairs.size());
        checkCudaErrors(cudaMemcpy(host_pairs.data(), cp_list,
            host_pairs.size() * sizeof(CollisionPair), cudaMemcpyDeviceToHost));
        checkCudaErrors(cudaMemcpy(host_masks.data(), deviceContactMasks,
            host_masks.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        if (count_contacts) {
            for (uint8_t& mask : host_masks) {
                const uint8_t points = mask >> 2;
                timings->active_manifolds += points != 0;
                timings->contact_points += points;
                mask &= 3;
            }
        }

        const auto schedule_start = timings ? ProfileClock::now() : ProfileClock::time_point{};
        if (timings) timings->contacts_and_download_ms = Milliseconds(schedule_start - phase_start).count();
        const auto schedule = avbd_step::build_schedule(uint32_t(n), host_pairs, host_masks, timings);
        const auto upload_start = timings ? ProfileClock::now() : ProfileClock::time_point{};
        if (timings) timings->schedule_ms = Milliseconds(upload_start - schedule_start).count();
        if (!schedule.incident.empty()) {
            checkCudaErrors(cudaMemcpy(deviceContactOffsets, schedule.offsets.data(),
                schedule.offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            checkCudaErrors(cudaMemcpy(deviceIncidentPairs, schedule.incident.data(),
                schedule.incident.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            checkCudaErrors(cudaMemcpy(deviceColorBodies, schedule.bodies.data(),
                schedule.bodies.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (timings) timings->schedule_upload_ms = Milliseconds(ProfileClock::now() - upload_start).count();

            if (frictionCoefficient > 0.0f) {
                const auto start = timings ? ProfileClock::now() : ProfileClock::time_point{};
                friction_schedule = avbd_step::build_friction_schedule(uint32_t(n), host_pairs, host_masks);
                if (friction_schedule.pairs.size() > frictionCapacity) {
                    const size_t capacity = std::max(friction_schedule.pairs.size(),
                        std::min(size_t(maxCollisionCount), 2 * frictionCapacity));
                    frictionCapacity = 0;
                    checkCudaErrors(cudaFree(deviceFrictionPairs));
                    deviceFrictionPairs = nullptr;
                    checkCudaErrors(cudaFree(deviceFrictionImpulses));
                    deviceFrictionImpulses = nullptr;
                    checkCudaErrors(cudaMalloc(&deviceFrictionPairs, capacity * sizeof(*deviceFrictionPairs)));
                    checkCudaErrors(cudaMalloc(&deviceFrictionImpulses, capacity * sizeof(*deviceFrictionImpulses)));
                    frictionCapacity = capacity;
                }
                checkCudaErrors(cudaMemcpy(deviceFrictionPairs, friction_schedule.pairs.data(),
                    friction_schedule.pairs.size() * sizeof(*deviceFrictionPairs), cudaMemcpyHostToDevice));
                if (timings) timings->friction_schedule_ms = Milliseconds(ProfileClock::now() - start).count();
            }

            constexpr int iterations = 6;
            for (int iteration = 0; iteration < iterations; ++iteration) {
                for (size_t color = 1; color < schedule.color_offsets.size(); ++color) {
                    const uint32_t first = schedule.color_offsets[color - 1];
                    const uint32_t count = schedule.color_offsets[color] - first;
                    const uint32_t blocks = (count - 1) / BLOCK + 1;
                    avbd_step::solve_color<<<blocks, BLOCK>>>(
                        deviceBodies, deviceStepBodies, cp_list, deviceManifolds,
                        deviceContactOffsets, deviceIncidentPairs,
                        deviceColorBodies + first, count, dt);
                    checkCudaErrors(cudaGetLastError());
                }
                avbd_step::update_contact_forces<<<pairBlocks, BLOCK>>>(
                    deviceBodies, cp_list, deviceManifolds, pairCount, dt);
                checkCudaErrors(cudaGetLastError());
            }
        }
    }

    avbd_step::update_velocities<<<blocks_per_grid, BLOCK>>>(
        deviceBodies, deviceStepBodies, n, dt);
    checkCudaErrors(cudaGetLastError());

    if (!friction_schedule.pairs.empty()) {
        if (timings) checkCudaErrors(cudaEventRecord(profileStart));
        checkCudaErrors(cudaMemsetAsync(deviceFrictionImpulses, 0,
            friction_schedule.pairs.size() * sizeof(*deviceFrictionImpulses)));
        constexpr int friction_sweeps = 4;
        for (int sweep = 0; sweep < friction_sweeps; ++sweep) {
            for (size_t color = 1; color < friction_schedule.offsets.size(); ++color) {
                const uint64_t first = friction_schedule.offsets[color - 1];
                const uint64_t count = friction_schedule.offsets[color] - first;
                const auto blocks = static_cast<unsigned int>((count - 1) / BLOCK + 1);
                avbd_step::solve_friction_color<<<blocks, BLOCK>>>(
                    deviceBodies, cp_list, deviceManifolds, deviceFrictionPairs,
                    deviceFrictionImpulses, first, count, frictionCoefficient * dt);
                checkCudaErrors(cudaGetLastError());
            }
        }
        if (timings) checkCudaErrors(cudaEventRecord(profileEnd));
    }

    //Output
    //  Write new bodies as Transforms for Vulkan vertex shader to read
    build_render_transforms<<<blocks_per_grid, BLOCK>>>(
        deviceBodies, 
        device_BODY_FROM_LOCALS, 
        device_BODY_FROM_LOCAL_NORMALS, 
        CLIP_FROM_WORLD, 
        output, 
        bodyCount);
    
    checkCudaErrors(cudaGetLastError());             // Check the launch.
    checkCudaErrors(cudaStreamSynchronize(nullptr)); // Check execution and flush printf.
    if (timings && !friction_schedule.pairs.empty()) {
        float solve_ms = 0.0f;
        checkCudaErrors(cudaEventElapsedTime(&solve_ms, profileStart, profileEnd));
        timings->friction_solve_ms = solve_ms;
    }
}
