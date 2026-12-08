#include <PhysicsSystem.hpp>
#include <CudaHelpers.hpp>

constexpr int BLOCK = 128;//threads per block


__global__ void build_render_transforms(
    const RigidBody* bodies,
    const mat4* BODY_FROM_LOCALS,
    const mat4* BODY_FROM_LOCAL_NORMALS,
    mat4 CLIP_FROM_WORLD,
    Transform* output,
    uint32_t body_count
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) printf("kernel entered: body_count=%u\n", body_count);
    if (i >= body_count) return;

    const mat4 rotation = mat4::rotate(bodies[i].orientation);
    if (i == 0) printf("rotate OK\n");

    const mat4 translation = mat4::translate(bodies[i].position);
    if (i == 0) printf("translate OK\n");

    const mat4 world_from_body = translation * rotation;
    if (i == 0) printf("multiply OK\n");
    const mat4 world_from_local = world_from_body * BODY_FROM_LOCALS[i];



    output[i].WORLD_FROM_LOCAL = world_from_local;
    output[i].CLIP_FROM_LOCAL = CLIP_FROM_WORLD * world_from_local;
    output[i].WORLD_FROM_LOCAL_NORMAL = rotation * BODY_FROM_LOCAL_NORMALS[i];

    const mat4& clip = output[i].CLIP_FROM_LOCAL;
    printf("body %u world=(%g,%g,%g) clip=(%g,%g,%g,%g)\n",
       i,
       world_from_local[12], world_from_local[13], world_from_local[14],
       clip[12], clip[13], clip[14], clip[15]);
}


void PhysicsSystem::AVBD_step(PhysicsInput input, const mat4& CLIP_FROM_WORLD, Transform *output){

    std::cerr << "AVBD_step entered, bodyCount=" << bodyCount << std::endl;
    if (bodyCount == 0) return;
    

    //AABBs
    //	current poses -> object AABBs

    //LBVH construction
    //	objects AABBs-> LBVH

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
    uint32_t blocks_per_grid = (bodyCount - 1) / BLOCK + 1;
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


__global__ void poses_to_AABBs(RigidBody * bodies){
    
}


