#pragma once
#include <vulkan/vulkan_core.h>



void* exportMemoryHandle(VkDevice device, VkDeviceMemory memory);
void *exportSemaphoreHandle(VkDevice device, VkSemaphore semaphore);
void closeInteropHandle(void* handle);