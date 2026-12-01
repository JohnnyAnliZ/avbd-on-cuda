#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>

inline void checkCudaErrors(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(result));
    }
}

inline cudaExternalMemory_t importCudaMemory(
    void* handle, std::size_t allocationSize
) {
    cudaExternalMemoryHandleDesc desc{};
    desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    desc.handle.win32.handle = handle;
    desc.size = allocationSize;

    cudaExternalMemory_t memory = nullptr;
    checkCudaErrors(cudaImportExternalMemory(&memory, &desc));
    return memory;
}