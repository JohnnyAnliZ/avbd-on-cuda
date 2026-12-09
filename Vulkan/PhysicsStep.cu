#include <PhysicsSystem.hpp>
#include <CudaHelpers.hpp>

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

    uint32_t blocks_per_grid = (bodyCount - 1) / BLOCK + 1;

    const vec3 worldMin{-5.0f, -5.0f, -2.0f};
    const vec3 worldMax{ 5.0f,  5.0f,  8.0f};

    //AABBs
    //	current poses -> object AABBs
    poses_to_AABBs<<<blocks_per_grid, BLOCK>>>(deviceBodies, deviceAABBs, bodyCount);

    //LBVH construction
    //	objects AABBs-> LBVH
    compute_morton_keys<<<blocks_per_grid, BLOCK>>>(deviceAABBs,deviceMortonKeys, bodyCount, worldMin, worldMax);

    //LBVH traversal 
    //	LBVH -> potential collision pair indices

    //Narrow-phase
    //	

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


