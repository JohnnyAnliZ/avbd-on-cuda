#include "PhysicsSystem.hpp"
#include "CudaHelpers.hpp"
#include <cub/device/device_radix_sort.cuh>

uint32_t cp_list_size_heuristic(uint32_t bodies){
    if(bodies < 65){
        return bodies * (bodies - 1) / 2;
    }
    else{
        return 32 * bodies;
    }
}


void PhysicsSystem::initialize(const RigidBody *bodies, const mat4 *BODY_FROM_LOCALS, const mat4 *BODY_FROM_LOCAL_NORMALS, size_t count){
    if (deviceBodies != nullptr) throw std::runtime_error("Physics already initialized");
    if(count == 0) return;

    {//deviceBodies
        RigidBody *allocation = nullptr;
        const size_t bytes = count * sizeof(RigidBody);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cudaError_t result = cudaMemcpy(
            allocation, bodies, bytes, cudaMemcpyHostToDevice
        );

        if (result != cudaSuccess) {
            cudaFree(allocation);
            checkCudaErrors(result);
        }

        deviceBodies = allocation;
    }

    {//deviceAABBs
        AABB *allocation = nullptr;
        const size_t bytes = count * sizeof(AABB);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        deviceAABBs = allocation;
    }

    {//deviceMortonKeys
        uint64_t *allocation = nullptr;
        const size_t bytes = count * sizeof(uint64_t);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        deviceMortonKeys = allocation;
    }

    {//deviceSortedMortonKeys
        uint64_t *allocation = nullptr;
        const size_t bytes = count * sizeof(uint64_t);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        deviceSortedMortonKeys = allocation;
    }

    {//ask for how many bytes of temporary GPU memory is needed for CUB to radix sort the morton codes
        //this function populates sortTempBytes (it's passed in as non-const reference)
        checkCudaErrors(cub::DeviceRadixSort::SortKeys(nullptr, sortTempBytes, deviceMortonKeys, deviceSortedMortonKeys, count));
        checkCudaErrors(cudaMalloc(&deviceSortTemp, sortTempBytes));
    }

    // 2n - 1 nodes when n > 0 
    if(count > 0){
        BVHNode *allocation = nullptr;
        const size_t bytes = count * sizeof(BVHNode);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        nodes = allocation;
    }

    if(count > 1){//deviceSortedMortonKeys
        int *allocation = nullptr;
        const size_t bytes = (count-1) * sizeof(int);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        arrivals = allocation;
    }

    {//cp_list
        CollisionPair *allocation = nullptr;
        maxCollisionCount = cp_list_size_heuristic(count);
        const size_t bytes = maxCollisionCount * sizeof(CollisionPair);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cp_list = allocation;
    }

    {//deviceCollisionCount_ptr
        uint64_t *allocation = nullptr;
        const size_t bytes = sizeof(uint64_t);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        deviceCollisionCount_ptr = allocation;
    }

    {//deviceSATResults
        SATResult *allocation = nullptr;
        const size_t bytes = maxCollisionCount * sizeof(SATResult);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        deviceSATResults = allocation;
    }


    {//device_BODY_FROM_LOCALS
        mat4 *allocation = nullptr;
        const size_t bytes = count * sizeof(mat4);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cudaError_t result = cudaMemcpy(
            allocation, BODY_FROM_LOCALS, bytes, cudaMemcpyHostToDevice
        );

        if (result != cudaSuccess) {
            cudaFree(allocation);
            checkCudaErrors(result);
        }

        device_BODY_FROM_LOCALS = allocation;
    }

    {//device_BODY_FROM_LOCAL_NORMALS
        mat4 *allocation = nullptr;
        const size_t bytes = count * sizeof(mat4);
        checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&allocation), bytes));

        cudaError_t result = cudaMemcpy(
            allocation, BODY_FROM_LOCAL_NORMALS, bytes, cudaMemcpyHostToDevice
        );

        if (result != cudaSuccess) {
            cudaFree(allocation);
            checkCudaErrors(result);
        }

        device_BODY_FROM_LOCAL_NORMALS = allocation;
    }
    
    bodyCount = count;

}

PhysicsSystem::~PhysicsSystem(){
    if(deviceBodies != nullptr) cudaFree(deviceBodies);
    if (device_BODY_FROM_LOCALS) cudaFree(device_BODY_FROM_LOCALS);
    if (device_BODY_FROM_LOCAL_NORMALS) cudaFree(device_BODY_FROM_LOCAL_NORMALS);
}