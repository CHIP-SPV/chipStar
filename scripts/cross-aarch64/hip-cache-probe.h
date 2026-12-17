// Only used with -E. Require both views, including through hipcc.bin.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__SPIRV__)
mali_cache_device
#elif defined(__HIP__) && defined(__aarch64__) && !defined(__HIP_DEVICE_COMPILE__)
mali_cache_host
#endif
