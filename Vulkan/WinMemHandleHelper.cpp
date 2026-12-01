#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define VK_USE_PLATFORM_WIN32_KHR

#include <windows.h>
#include <vulkan/vulkan.h>
#include "WinMemHandleHelper.hpp"
#include <stdexcept>
#include "VK.hpp"

void* exportMemoryHandle(VkDevice device, VkDeviceMemory memory) {
    auto getHandle =
        reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(
            vkGetDeviceProcAddr(device, "vkGetMemoryWin32HandleKHR")
        );

    if (!getHandle) {
        throw std::runtime_error("Memory handle export unavailable");
    }

    VkMemoryGetWin32HandleInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
    info.memory = memory;
    info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;

    HANDLE handle = nullptr;
    VK(getHandle(device, &info, &handle));

    return handle;
}

void closeInteropHandle(void* handle) {
    CloseHandle(handle);
}


void *exportSemaphoreHandle(VkDevice device, VkSemaphore semaphore){
    auto getSemaphore =
        reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
            vkGetDeviceProcAddr(device, "vkGetSemaphoreWin32HandleKHR")
        );

    if (!getSemaphore) {
        throw std::runtime_error("Memory handle export unavailable");
    }

    // Export semaphore handle.
    VkSemaphoreGetWin32HandleInfoKHR semaphore_handle_info{};
    semaphore_handle_info.sType =
        VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
    semaphore_handle_info.semaphore = semaphore;
    semaphore_handle_info.handleType =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;

    HANDLE semaphore_handle = nullptr;
    VK(getSemaphore(
        device,
        &semaphore_handle_info,
        &semaphore_handle
    ));

    return semaphore_handle;
}
