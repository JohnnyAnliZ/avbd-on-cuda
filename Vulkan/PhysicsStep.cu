#include <PhysicsSystem.hpp>
#include <CudaHelpers.hpp>
#include <cuda/atomic>
#include <cub/device/device_radix_sort.cuh>


constexpr int BLOCK = 128;//threads per block

__global__ void poses_to_AABBs(const RigidBody *bodies, AABB *aabb_output, uint32_t count){
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const RigidBody &body = bodies[i];
    const mat4 r = mat4::rotate(body.orientation);
    const vec3 &h = body.halfExtents;
    const vec3 &p = body.position;

    const vec3 e{
        fabsf(r[0])*h.x + fabsf(r[4])*h.y + fabsf(r[8])*h.z,
        fabsf(r[1])*h.x + fabsf(r[5])*h.y + fabsf(r[9])*h.z,
        fabsf(r[2])*h.x + fabsf(r[6])*h.y + fabsf(r[10])*h.z,
    };

    aabb_output[i].min = vec3{p.x - e.x, p.y - e.y, p.z - e.z};
    aabb_output[i].max = vec3{p.x + e.x, p.y + e.y, p.z + e.z};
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

__global__ void compute_morton_keys(const AABB *aabbs, uint64_t *morton_keys_output, uint32_t count, vec3 worldMin, vec3 worldMax){
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const AABB &aabb = aabbs[i];

    vec3 center = 0.5f * (aabb.min + aabb.max);

    // quantize it
    const uint32_t x = quantize_axis(center.x, worldMin.x, worldMax.x);
    const uint32_t y = quantize_axis(center.y, worldMin.y, worldMax.y);
    const uint32_t z = quantize_axis(center.z, worldMin.z, worldMax.z);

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

        if (!checkOverlap(query, node.bounds)) continue;

        if (nodeIndex >= leafBase) {
            const int otherLeaf = nodeIndex - leafBase;
            if (otherLeaf <= queryLeaf) continue; // Skip self-pairs and duplicates.

            const uint32_t otherBody =
                static_cast<uint32_t>(sortedKeys[otherLeaf]);

            const auto slot = atomicAdd(static_cast<unsigned long long *>(pairCount), 1ULL);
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

static __device__ float sat_dot(const vec3& a, const vec3& b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

static __device__ vec3 sat_cross(const vec3& a, const vec3& b) {
    return vec3{
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x,
    };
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
    return box.half[0] * fabsf(sat_dot(box.axes[0], axis))
         + box.half[1] * fabsf(sat_dot(box.axes[1], axis))
         + box.half[2] * fabsf(sat_dot(box.axes[2], axis));
}

// Returns false if this axis separates the two boxes.
static __device__ bool sat_test_axis(
    const SATBox& a, const SATBox& b, const vec3& centerDelta,
    vec3 axis, int axisA, int axisB, SATResult& best
) {
    const float lengthSquared = sat_dot(axis, axis);
    if (lengthSquared < 1e-12f) return true; // Parallel edge axes.

    // Compare depths along unit axes so all 15 tests use the same units.
    axis *= rsqrtf(lengthSquared);

    const float separation = sat_dot(centerDelta, axis);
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
                               sat_cross(a.axes[i], b.axes[j]), i, j, best))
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



void PhysicsSystem::AVBD_step(PhysicsInput input, const mat4& CLIP_FROM_WORLD, Transform *output){
    if (bodyCount == 0) return;
    const int n = static_cast<int>(bodyCount);

    uint32_t blocks_per_grid = (n - 1) / BLOCK + 1;

    //temporary world bounds for LBVH
    const vec3 worldMin{-5.0f, -5.0f, -2.0f};
    const vec3 worldMax{ 5.0f,  5.0f,  8.0f};

    //AABBs
    //	current poses -> object AABBs
    poses_to_AABBs<<<blocks_per_grid, BLOCK>>>(deviceBodies, deviceAABBs, n);
    checkCudaErrors(cudaGetLastError());

    //LBVH construction
    //	objects AABBs-> LBVH
    compute_morton_keys<<<blocks_per_grid, BLOCK>>>(deviceAABBs, deviceMortonKeys, n, worldMin, worldMax); //AABBs -> morton keys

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
    
    //LBVH traversal 
    //	LBVH -> potential collision pair indices
    checkCudaErrors(cudaMemsetAsync(deviceCollisionCount_ptr, 0, sizeof(uint64_t)));

    findPotentialCollisions<<<blocks_per_grid, BLOCK>>>( 
        cp_list, deviceCollisionCount_ptr, maxCollisionCount, nodes, deviceSortedMortonKeys, n);
    checkCudaErrors(cudaGetLastError());

    //Narrow-phase
    //  SAT results are aligned with collision pairs
    const uint64_t pairCount = *deviceCollisionCount_ptr;
    if (pairCount > 0) {
        const auto pairBlocks = static_cast<unsigned int>((pairCount - 1) / BLOCK + 1);

        narrow_phase<<<pairBlocks, BLOCK>>>(
            deviceBodies, cp_list, pairCount, deviceSATResults);
        checkCudaErrors(cudaGetLastError());
    }

    //Graph coloring
    //	contacting dynamic bodies must have different colors.
    
    //AVBD solve (N iterations)
    //	colored bodies with transforms and velocities -> new transforms and velocities

    //AVBD update
    //	apply 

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
}


