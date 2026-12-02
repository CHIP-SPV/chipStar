/*
 * Copyright (c) 2021-26 chipStar developers
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/**
 * @file CHIPBackendVulkan.cc
 * @brief chipStar backend that runs HIP on Vulkan compute (CHIP_BE=vulkan).
 *
 * The one translation unit that defines VMA_IMPLEMENTATION.
 */

#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"

#include "CHIPBackendVulkan.hh"
#include "../../ModuleCache.hh"

#include "../../CHIPException.hh"
#include "../../Utils.hh"
#include "../../logging.hh"
#include <set>
#include <string_view>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <list>
#include <unordered_set>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
// Throws Err with Msg unless R is VK_SUCCESS.
inline void checkVk(VkResult R, const char *Msg, hipError_t Err) {
  if (R != VK_SUCCESS) {
    CHIPERR_LOG_AND_THROW(std::string(Msg) +
                              " VkResult=" + std::to_string(static_cast<int>(R)),
                          Err);
  }
}

// Routes validation messages to the chipStar log at their severity.
VKAPI_ATTR VkBool32 VKAPI_CALL chipVkDebugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT Severity,
    VkDebugUtilsMessageTypeFlagsEXT /*Type*/,
    const VkDebugUtilsMessengerCallbackDataEXT *Data, void * /*UserData*/) {
  if (!Data || !Data->pMessage)
    return VK_FALSE;
  if (Severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
    logError("[VK] {}", Data->pMessage);
  } else if (Severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
    logWarn("[VK] {}", Data->pMessage);
  } else if (Severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
    logInfo("[VK] {}", Data->pMessage);
  } else {
    logDebug("[VK] {}", Data->pMessage);
  }
  return VK_FALSE; // Per spec: app must return VK_FALSE from this callback.
}

// True iff the CHIP_VK_VALIDATION env var is on.
bool chipVkValidationRequested() {
  std::string Val;
  if (!readEnvVar("CHIP_VK_VALIDATION", Val, /*Lower=*/true))
    return false;
  return Val == "on" || Val == "1" || Val == "true" || Val == "yes";
}

// True iff `Name` appears in the (LayerName, ExtensionName) list returned by
// the corresponding Vulkan enumeration call.
template <typename TProp, typename TName>
bool vkPropertyListContains(const std::vector<TProp> &Props, TName TProp::*Field,
                            const char *Name) {
  for (const auto &P : Props) {
    if (std::strcmp(P.*Field, Name) == 0)
      return true;
  }
  return false;
}
} // namespace

static thread_local bool InCallbackThread = false;
static thread_local CHIPCallbackDataVulkan *RunningCallback = nullptr;

static bool gpuReadyDone(chipstar::CallbackData *Cb) {
  if (!Cb->GpuReady)
    return true;
  LOCK(Cb->GpuReady->EventMtx);
  Cb->GpuReady->updateFinishStatus(false);
  return Cb->GpuReady->getEventStatus() == EVENT_STATUS_RECORDED;
}

// The queues with a timeline value that failed to signal.
static std::mutex FailedSignalMtx;
static std::set<CHIPQueueVulkan *> FailedSignalQueues;

static void openGate(CHIPCallbackDataVulkan *Cb) {
  if (!Cb || Cb->GateOpen)
    return;
  auto *Q = static_cast<CHIPQueueVulkan *>(Cb->ChipQueue);
  if (!Q->signalTimelineValue(Cb->DoneValue)) {
    std::lock_guard<std::mutex> Lock(FailedSignalMtx);
    FailedSignalQueues.insert(Q);
  }
  Cb->GateOpen = true;
}

// A queued callback's gate opens only once its GpuReady is done, which keeps
// the timeline signals in increasing order.
static void openCallbackGates() {
  openGate(RunningCallback);
  LOCK(Backend->CallbackQueueMtx);
  for (size_t I = Backend->CallbackQueue.size(); I > 0; --I) {
    auto *Cb = Backend->CallbackQueue.front();
    Backend->CallbackQueue.pop();
    Backend->CallbackQueue.push(Cb);
    if (Cb && gpuReadyDone(Cb))
      openGate(static_cast<CHIPCallbackDataVulkan *>(Cb));
  }
}

static bool allGatesOpen() {
  if (RunningCallback && !RunningCallback->GateOpen)
    return false;
  LOCK(Backend->CallbackQueueMtx);
  bool AllOpen = true;
  for (size_t I = Backend->CallbackQueue.size(); I > 0; --I) {
    auto *Cb = Backend->CallbackQueue.front();
    Backend->CallbackQueue.pop();
    Backend->CallbackQueue.push(Cb);
    AllOpen &= !Cb || static_cast<CHIPCallbackDataVulkan *>(Cb)->GateOpen;
  }
  return AllOpen;
}

// On the callback thread the gate opens rather than the wait deadlocking on it.
template <class F> static VkResult waitGated(F Wait) {
  if (!InCallbackThread)
    return Wait(UINT64_MAX);
  VkResult R;
  while ((R = Wait(1000000)) == VK_TIMEOUT)
    openCallbackGates();
  return R;
}

// ============================================================================
// CHIPEventVulkan
// ============================================================================

CHIPEventVulkan::CHIPEventVulkan(chipstar::Context *Ctx,
                                 chipstar::EventFlags Flags)
    : chipstar::Event(Ctx, Flags) {
  Fence_ = VK_NULL_HANDLE;
  TimestampSlot_ = -1;
  HostTimestamp_ = 0;
  Timestamp_ = UINT64_MAX;

  // Staging buffer reclaim treats an event without a fence as complete.
  if (Ctx) {
    auto *VkCtx = static_cast<CHIPContextVulkan *>(Ctx);
    if (auto *Dev = VkCtx->getVulkanDevice()) {
      Fence_ = Dev->acquireFence();
    }
  }
}

CHIPEventVulkan::~CHIPEventVulkan() {
  if (ChipContext_) {
    auto *VkCtx = static_cast<CHIPContextVulkan *>(ChipContext_);
    if (auto *Dev = VkCtx->getVulkanDevice()) {
      if (Fence_ != VK_NULL_HANDLE) {
        // A user event may be destroyed while its recording is pending.
        if (EventStatus_ == EVENT_STATUS_RECORDING)
          waitGated([&](uint64_t T) {
            return vkWaitForFences(Dev->getLogicalDevice(), 1, &Fence_,
                                   VK_TRUE, T);
          });
        Dev->releaseFence(Fence_);
        Fence_ = VK_NULL_HANDLE;
      }
      if (TimestampSlot_ >= 0) {
        Dev->releaseTimestampSlot(TimestampSlot_);
        TimestampSlot_ = -1;
      }
      if (IpcSem_ != VK_NULL_HANDLE)
        vkDestroySemaphore(Dev->getLogicalDevice(), IpcSem_, nullptr);
    }
  }
  if (IpcTarget_)
    munmap(IpcTarget_, sizeof(uint64_t));
  if (IpcSemFd_ >= 0)
    close(IpcSemFd_);
  if (IpcShmFd_ >= 0)
    close(IpcShmFd_);
}

namespace {
// What hipIpcGetEventHandle stores in hipIpcEventHandle_t::reserved.
struct IpcEventHandleVulkan {
  uint32_t Magic;
  int32_t Pid;
  int32_t SemFd;
  int32_t ShmFd;
  uint8_t UUID[2 * VK_UUID_SIZE];
};
static_assert(sizeof(IpcEventHandleVulkan) <= HIP_IPC_HANDLE_SIZE);
constexpr uint32_t IpcEventMagic = 0x43565049; // "IPVC"
} // namespace

void CHIPEventVulkan::getIpcHandle(hipIpcEventHandle_t *Handle) {
#ifndef __linux__
  CHIPERR_LOG_AND_THROW("IPC events need Linux memfd and pidfd",
                        hipErrorNotSupported);
#else
  auto *Dev = static_cast<CHIPContextVulkan *>(ChipContext_)->getVulkanDevice();
  if (!Dev->hasIpcSemaphore())
    CHIPERR_LOG_AND_THROW("Vulkan device cannot export timeline semaphores",
                          hipErrorNotSupported);
  // Each step keeps its result only on success, so a retry resumes.
  if (IpcSemFd_ < 0) {
    // Records made before now are not signaled on the new semaphore.
    if (EventStatus_ == EVENT_STATUS_RECORDING)
      wait();
    if (IpcShmFd_ < 0) {
      int Fd = memfd_create("chipstar-ipc-event", MFD_CLOEXEC);
      if (Fd >= 0 && ftruncate(Fd, sizeof(uint64_t)) != 0) {
        close(Fd);
        Fd = -1;
      }
      if (Fd < 0)
        CHIPERR_LOG_AND_THROW("memfd_create failed", hipErrorOutOfMemory);
      IpcShmFd_ = Fd;
    }
    if (!IpcTarget_) {
      void *P = mmap(nullptr, sizeof(uint64_t), PROT_READ | PROT_WRITE,
                     MAP_SHARED, IpcShmFd_, 0);
      if (P == MAP_FAILED)
        CHIPERR_LOG_AND_THROW("mmap failed", hipErrorOutOfMemory);
      IpcTarget_ = static_cast<uint64_t *>(P);
    }
    if (IpcSem_ == VK_NULL_HANDLE)
      IpcSem_ = Dev->createIpcSemaphore(true);
    VkSemaphoreGetFdInfoKHR FdInfo{};
    FdInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    FdInfo.semaphore = IpcSem_;
    FdInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int Fd = -1;
    checkVk(Dev->getSemaphoreFdFn()(Dev->getLogicalDevice(), &FdInfo, &Fd),
            "vkGetSemaphoreFdKHR failed", hipErrorOutOfMemory);
    IpcSemFd_ = Fd;
  }
  IpcEventHandleVulkan H{IpcEventMagic, static_cast<int32_t>(getpid()),
                         IpcSemFd_, IpcShmFd_, {}};
  std::memcpy(H.UUID, Dev->getIpcUUID(), sizeof(H.UUID));
  std::memset(Handle->reserved, 0, sizeof(Handle->reserved));
  std::memcpy(Handle->reserved, &H, sizeof(H));
#endif
}

void CHIPEventVulkan::openIpc(int SemFd, int ShmFd) {
  auto *Dev = static_cast<CHIPContextVulkan *>(ChipContext_)->getVulkanDevice();
  Flags_ = chipstar::EventFlags(hipEventDisableTiming | hipEventInterprocess);
  IpcOpened_ = true;
  Dev->releaseFence(Fence_);
  Fence_ = VK_NULL_HANDLE;
  void *P = mmap(nullptr, sizeof(uint64_t), PROT_READ, MAP_SHARED, ShmFd, 0);
  close(ShmFd);
  if (P == MAP_FAILED) {
    close(SemFd);
    CHIPERR_LOG_AND_THROW("mmap of the IPC event page failed",
                          hipErrorMapFailed);
  }
  IpcTarget_ = static_cast<uint64_t *>(P);
  IpcSem_ = Dev->createIpcSemaphore(false);
  VkImportSemaphoreFdInfoKHR Import{};
  Import.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
  Import.semaphore = IpcSem_;
  Import.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
  Import.fd = SemFd;
  VkResult R = Dev->importSemaphoreFdFn()(Dev->getLogicalDevice(), &Import);
  if (R != VK_SUCCESS)
    close(SemFd); // A failed import leaves the fd with the caller.
  checkVk(R, "vkImportSemaphoreFdKHR failed", hipErrorMapFailed);
  EventStatus_ = EVENT_STATUS_RECORDING;
}

VkSemaphore CHIPDeviceVulkan::createIpcSemaphore(bool Export) {
  VkExportSemaphoreCreateInfo ExportInfo{};
  ExportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
  ExportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
  VkSemaphoreTypeCreateInfo TypeInfo{};
  TypeInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  TypeInfo.pNext = Export ? &ExportInfo : nullptr;
  TypeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo CI{};
  CI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  CI.pNext = &TypeInfo;
  VkSemaphore Sem = VK_NULL_HANDLE;
  checkVk(vkCreateSemaphore(LogicalDevice_, &CI, nullptr, &Sem),
          "vkCreateSemaphore (IPC) failed", hipErrorOutOfMemory);
  return Sem;
}

chipstar::Event *
CHIPBackendVulkan::openIpcEvent(chipstar::Context *ChipCtx,
                                const hipIpcEventHandle_t &Handle) {
#ifndef __linux__
  CHIPERR_LOG_AND_THROW("IPC events need Linux memfd and pidfd",
                        hipErrorNotSupported);
#else
  IpcEventHandleVulkan H;
  std::memcpy(&H, Handle.reserved, sizeof(H));
  if (H.Magic != IpcEventMagic)
    CHIPERR_LOG_AND_THROW("Invalid IPC event handle", hipErrorInvalidValue);
  if (H.Pid == getpid())
    CHIPERR_LOG_AND_THROW("IPC event handle opened in its own process",
                          hipErrorInvalidContext);
  auto *Dev = static_cast<CHIPContextVulkan *>(ChipCtx)->getVulkanDevice();
  if (!Dev->hasIpcSemaphore())
    CHIPERR_LOG_AND_THROW("Vulkan device cannot import timeline semaphores",
                          hipErrorNotSupported);
  if (std::memcmp(H.UUID, Dev->getIpcUUID(), sizeof(H.UUID)) != 0)
    CHIPERR_LOG_AND_THROW("IPC event handle is from another device or driver",
                          hipErrorInvalidValue);

  // Copies the exporter's fds into this process.
  int PidFd = static_cast<int>(syscall(SYS_pidfd_open, H.Pid, 0));
  if (PidFd < 0)
    CHIPERR_LOG_AND_THROW("pidfd_open of the exporting process failed",
                          hipErrorMapFailed);
  int SemFd = static_cast<int>(syscall(SYS_pidfd_getfd, PidFd, H.SemFd, 0));
  int ShmFd = static_cast<int>(syscall(SYS_pidfd_getfd, PidFd, H.ShmFd, 0));
  close(PidFd);
  if (SemFd < 0 || ShmFd < 0) {
    if (SemFd >= 0)
      close(SemFd);
    if (ShmFd >= 0)
      close(ShmFd);
    CHIPERR_LOG_AND_THROW("pidfd_getfd failed (needs ptrace access to the "
                          "exporting process)",
                          hipErrorMapFailed);
  }
  std::unique_ptr<CHIPEventVulkan> Event(new CHIPEventVulkan(ChipCtx));
  Event->openIpc(SemFd, ShmFd);
  return Event.release();
#endif
}

bool CHIPEventVulkan::updateFinishStatus(bool ThrowErrorIfNotReady) {
  isDeletedSanityCheck();

  if (IpcOpened_) {
    auto *Dev =
        static_cast<CHIPContextVulkan *>(ChipContext_)->getVulkanDevice();
    uint64_t Value = 0;
    checkVk(vkGetSemaphoreCounterValue(Dev->getLogicalDevice(), IpcSem_,
                                       &Value),
            "vkGetSemaphoreCounterValue (IPC) failed", hipErrorTbd);
    bool Done = Value >= __atomic_load_n(IpcTarget_, __ATOMIC_ACQUIRE);
    EventStatus_ = Done ? EVENT_STATUS_RECORDED : EVENT_STATUS_RECORDING;
    if (!Done && ThrowErrorIfNotReady)
      CHIPERR_LOG_AND_THROW("chipstar::Event Not Ready", hipErrorNotReady);
    return Done;
  }

  // Only a RECORDING event can become RECORDED.
  if (EventStatus_ != EVENT_STATUS_RECORDING)
    return false;

  auto *VkCtx = static_cast<CHIPContextVulkan *>(ChipContext_);
  auto *Dev = VkCtx ? VkCtx->getVulkanDevice() : nullptr;
  if (!Dev || Fence_ == VK_NULL_HANDLE) {
    if (ThrowErrorIfNotReady)
      CHIPERR_LOG_AND_THROW("Vulkan event has no fence to query",
                            hipErrorNotReady);
    return false;
  }

  VkResult Status = vkGetFenceStatus(Dev->getLogicalDevice(), Fence_);
  if (Status == VK_SUCCESS) {
    EventStatus_ = EVENT_STATUS_RECORDED;
    HostTimestamp_ = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    releaseDependencies();
    return true;
  }
  if (Status == VK_NOT_READY) {
    if (ThrowErrorIfNotReady)
      CHIPERR_LOG_AND_THROW("chipstar::Event Not Ready", hipErrorNotReady);
    return false;
  }
  if (ThrowErrorIfNotReady)
    checkVk(Status, "vkGetFenceStatus returned a hard error", hipErrorTbd);
  // Polled every 200us, so logged once; a waiting API call reports the error.
  if (!HardErrorLogged_) {
    HardErrorLogged_ = true;
    logError("vkGetFenceStatus returned a hard error VkResult={}",
             static_cast<int>(Status));
  }
  return false;
}

bool CHIPEventVulkan::wait() {
  isDeletedSanityCheck();

  if (IpcOpened_) {
    auto *Dev =
        static_cast<CHIPContextVulkan *>(ChipContext_)->getVulkanDevice();
    uint64_t Target = __atomic_load_n(IpcTarget_, __ATOMIC_ACQUIRE);
    VkSemaphoreWaitInfo WI{};
    WI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    WI.semaphoreCount = 1;
    WI.pSemaphores = &IpcSem_;
    WI.pValues = &Target;
    checkVk(vkWaitSemaphores(Dev->getLogicalDevice(), &WI, UINT64_MAX),
            "vkWaitSemaphores (IPC) failed", hipErrorTbd);
    LOCK(EventMtx);
    EventStatus_ = EVENT_STATUS_RECORDED;
    return true;
  }

  if (EventStatus_ == EVENT_STATUS_RECORDED)
    return true;

  auto *VkCtx = static_cast<CHIPContextVulkan *>(ChipContext_);
  auto *Dev = VkCtx ? VkCtx->getVulkanDevice() : nullptr;
  if (!Dev || Fence_ == VK_NULL_HANDLE ||
      EventStatus_ == EVENT_STATUS_INIT) {
    // A never recorded event is complete; its fence would never signal.
    LOCK(EventMtx);
    EventStatus_ = EVENT_STATUS_RECORDED;
    return true;
  }

  VkResult Status = waitGated([&](uint64_t T) {
    return vkWaitForFences(Dev->getLogicalDevice(), 1, &Fence_, VK_TRUE, T);
  });
  if (Status != VK_SUCCESS) {
    CHIPERR_LOG_AND_THROW("vkWaitForFences failed", hipErrorTbd);
  }

  {
    LOCK(EventMtx); // chipstar::Event::EventStatus_
    EventStatus_ = EVENT_STATUS_RECORDED;
    HostTimestamp_ = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }
  releaseDependencies();
  return true;
}

float CHIPEventVulkan::getElapsedTime(chipstar::Event *OtherIn) {
  auto *Other = static_cast<CHIPEventVulkan *>(OtherIn);

  if (this->getContext() != Other->getContext())
    CHIPERR_LOG_AND_THROW(
        "Attempted to get elapsed time between two events that are not part "
        "of the same context",
        hipErrorTbd);

  if (this->getEventStatus() == EVENT_STATUS_RECORDING)
    this->updateFinishStatus();
  if (Other != this && Other->getEventStatus() == EVENT_STATUS_RECORDING)
    Other->updateFinishStatus();

  if (!this->isFinished() || !Other->isFinished())
    CHIPERR_LOG_AND_THROW("one of the events hasn't finished",
                          hipErrorNotReady);

  auto *VkCtx = static_cast<CHIPContextVulkan *>(ChipContext_);
  auto *Dev = VkCtx ? VkCtx->getVulkanDevice() : nullptr;

  // Raw ticks of a timestamp slot; false if there are none.
  auto readSlot = [&](int32_t Slot, uint64_t &OutTicks) -> bool {
    if (!Dev || Slot < 0 || Dev->getTimestampQueryPool() == VK_NULL_HANDLE)
      return false;
    uint64_t Raw = 0;
    VkResult R = vkGetQueryPoolResults(
        Dev->getLogicalDevice(), Dev->getTimestampQueryPool(),
        static_cast<uint32_t>(Slot), /*queryCount=*/1, sizeof(Raw), &Raw,
        sizeof(Raw),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (R != VK_SUCCESS)
      return false;
    OutTicks = Raw;
    return true;
  };

  uint64_t StartedNs = 0;
  uint64_t FinishedNs = 0;
  bool HaveGpuStart = false, HaveGpuEnd = false;

  if (Dev) {
    uint64_t StartTicks = 0, EndTicks = 0;
    const auto &Limits = Dev->getProperties().limits;
    // Nanoseconds per tick.
    const double Period = static_cast<double>(Limits.timestampPeriod);

    if (readSlot(this->TimestampSlot_, StartTicks)) {
      Timestamp_ = static_cast<uint64_t>(
          static_cast<double>(StartTicks) * Period);
      StartedNs = Timestamp_;
      HaveGpuStart = true;
    }
    if (readSlot(Other->TimestampSlot_, EndTicks)) {
      Other->Timestamp_ = static_cast<uint64_t>(
          static_cast<double>(EndTicks) * Period);
      FinishedNs = Other->Timestamp_;
      HaveGpuEnd = true;
    }
    if (HaveGpuStart && HaveGpuEnd) {
      // Ticks wrap at the queue's timestampValidBits.
      uint32_t Bits = Dev->getTimestampValidBits();
      uint64_t Mask = Bits >= 64 ? UINT64_MAX : (1ull << Bits) - 1;
      uint64_t D = (EndTicks - StartTicks) & Mask;
      bool Neg = D > Mask / 2;
      uint64_t Ns = static_cast<uint64_t>(
          static_cast<double>(Neg ? ((Mask - D) + 1) & Mask : D) * Period);
      StartedNs = Neg ? Ns : 0;
      FinishedNs = Neg ? 0 : Ns;
    }
  }

  // Without device timestamps, use the host times completion was observed.
  if (!HaveGpuStart || !HaveGpuEnd) {
    StartedNs = this->HostTimestamp_;
    FinishedNs = Other->HostTimestamp_;
  }

  // Whole and fractional milliseconds apart, to keep float precision.
  bool Reversed = false;
  uint64_t Begin = StartedNs;
  uint64_t End = FinishedNs;
  if (End < Begin) {
    Reversed = true;
    std::swap(Begin, End);
  }
  int64_t ElapsedNs = static_cast<int64_t>(End - Begin);

  constexpr int64_t NsPerSec = 1000000000;
  int64_t WholeMs = (ElapsedNs / NsPerSec) * 1000;
  int64_t FracNs = ElapsedNs % NsPerSec;
  float FracMs = static_cast<float>(FracNs) / 1000000.0f;
  float Ms = static_cast<float>(WholeMs) + FracMs;
  if (Reversed)
    Ms = -Ms;
  return Ms;
}

void CHIPEventVulkan::hostSignal() {
  isDeletedSanityCheck();
  // Vulkan cannot signal a fence from the host; no GPU work waits on these
  // events, so marking them RECORDED is enough.
  LOCK(EventMtx);
  EventStatus_ = EVENT_STATUS_RECORDED;
  HostTimestamp_ = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
// ============================================================================
// CHIPCallbackDataVulkan
// ============================================================================
// The EventMonitor runs the callback once GpuReady completes, then signals
// DoneValue.

// Set while this thread runs drainDevicePrintf; its submits skip event tracking.
static thread_local bool InDrain = false;
// A stream callback is executing on the monitor thread.
static std::atomic<bool> CallbackRunning{false};

CHIPCallbackDataVulkan::CHIPCallbackDataVulkan(hipStreamCallback_t CallbackF,
                                                void *CallbackArgs,
                                                chipstar::Queue *ChipQueue)
    : chipstar::CallbackData(CallbackF, CallbackArgs, ChipQueue) {
  GpuReady = ChipQueue->enqueueMarkerImpl();
  // Later submits on the queue wait on the GPU until the callback has run.
  auto *QVk = static_cast<CHIPQueueVulkan *>(ChipQueue);
  DoneValue = QVk->reserveTimelineValue();
  if (GpuReady)
    GpuReady->Msg = "CallbackGpuReady";
}

// ============================================================================
// EventMonitorVulkan
// ============================================================================

EventMonitorVulkan::EventMonitorVulkan() = default;

EventMonitorVulkan::~EventMonitorVulkan() {
  // EventMonitor::stop() joins the thread.
}

/// Every 200us: update event status, run ready callbacks, drop finished events.
void EventMonitorVulkan::monitor() {
  logTrace("EventMonitorVulkan::monitor() started");
  while (true) {
    std::this_thread::sleep_for(std::chrono::microseconds(200));

    // try_to_lock: never stall a thread that is changing Events.
    {
      std::unique_lock<std::mutex> Lock(Backend->EventsMtx, std::try_to_lock);
      if (Lock.owns_lock()) {
        for (auto &Ev : Backend->Events) {
          if (!Ev)
            continue;
          if (Ev->getEventStatus() == EVENT_STATUS_RECORDED)
            continue;
          LOCK(Ev->EventMtx);
          Ev->updateFinishStatus(false);
        }
      }
    }

    // Every ready callback, not one per tick, which falls behind. A ready one
    // stays queued until it starts so a running callback can open its gate.
    while (true) {
      chipstar::CallbackData *CbData = nullptr;
      {
        LOCK(Backend->CallbackQueueMtx);
        for (size_t I = Backend->CallbackQueue.size(); I > 0; --I) {
          auto *Cb = Backend->CallbackQueue.front();
          Backend->CallbackQueue.pop();
          if (!Cb)
            continue;
          if (!CbData && gpuReadyDone(Cb)) {
            CbData = Cb;
            CallbackRunning = true;
          } else
            Backend->CallbackQueue.push(Cb);
        }
      }
      if (!CbData)
        break;
      // Outside the lock: callbacks may enqueue callbacks.
      auto *V = static_cast<CHIPCallbackDataVulkan *>(CbData);
      InCallbackThread = true;
      RunningCallback = V;
      CbData->execute(hipSuccess);
      CallbackRunning = false;
      InCallbackThread = false;
      RunningCallback = nullptr;
      openGate(V);
      delete V;
    }

    // Every waiter on a queue's timeline is stuck until its signal succeeds.
    {
      std::lock_guard<std::mutex> Lock(FailedSignalMtx);
      for (auto It = FailedSignalQueues.begin();
           It != FailedSignalQueues.end();)
        It = (*It)->retryFailedSignal() ? FailedSignalQueues.erase(It)
                                        : std::next(It);
    }

    // Drop finished events nothing depends on, except user events.
    {
      std::unique_lock<std::mutex> Lock(Backend->EventsMtx, std::try_to_lock);
      if (Lock.owns_lock()) {
        auto NewEnd = std::remove_if(
            Backend->Events.begin(), Backend->Events.end(),
            [](const std::shared_ptr<chipstar::Event> &Ev) {
              if (!Ev)
                return true;
              if (Ev->isUserEvent())
                return false;
              if (Ev->getEventStatus() != EVENT_STATUS_RECORDED)
                return false;
              LOCK(Ev->DependsOnListMtx);
              return Ev->DependsOnList.empty();
            });
        Backend->Events.erase(NewEnd, Backend->Events.end());
      }
    }

    {
      LOCK(EventMonitorMtx); // chipstar::EventMonitor::Stop
      if (Stop) {
        LOCK(Backend->CallbackQueueMtx);
        if (Backend->CallbackQueue.empty()) {
          logTrace("EventMonitorVulkan::monitor() exiting on Stop");
          return;
        }
      }
    }
  }
}

// ============================================================================
// CHIPModuleVulkan
// ============================================================================

CHIPModuleVulkan::CHIPModuleVulkan(const SPVModule &SrcMod)
    : chipstar::Module(SrcMod) {}

CHIPModuleVulkan::~CHIPModuleVulkan() {
  if (ChipDevice_ == nullptr)
    return;
  VkDevice Dev = ChipDevice_->getLogicalDevice();
  if (Dev == VK_NULL_HANDLE)
    return;
  for (auto &Kv : Pipelines_)
    if (Kv.second != VK_NULL_HANDLE)
      vkDestroyPipeline(Dev, Kv.second, nullptr);
  for (auto &Kv : PipelineLayouts_)
    if (Kv.second != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(Dev, Kv.second, nullptr);
  for (auto &Kv : DSLayouts_)
    if (Kv.second != VK_NULL_HANDLE)
      vkDestroyDescriptorSetLayout(Dev, Kv.second, nullptr);
  if (PipelineCache_ != VK_NULL_HANDLE)
    vkDestroyPipelineCache(Dev, PipelineCache_, nullptr);
  if (ShaderModule_ != VK_NULL_HANDLE)
    vkDestroyShaderModule(Dev, ShaderModule_, nullptr);
}

static size_t hashBytes(const void *Data, size_t Size) {
  return std::hash<std::string_view>{}(
      {static_cast<const char *>(Data), Size});
}

/// The module-cache artifact is this module's VkPipelineCache data, keyed by
/// the SPIR-V, the device and driver, the loaded libraries and the compiler
/// environment.
void CHIPModuleVulkan::createModulePipelineCache(std::string_view Spv) {
  namespace cache = chipstar::cache;
  VkDevice Dev = ChipDevice_->getLogicalDevice();
  std::string Key;
  cache::Entry Hit;
  if (ChipEnvVars.getModuleCacheDir().has_value()) {
    const VkPhysicalDeviceProperties &P = ChipDevice_->getProperties();
    cache::KeyBuilder KB;
    KB.add(cache::KeyField::BackendTag, "vulkan")
        .add(cache::KeyField::Il, Spv)
        .add(cache::KeyField::BuildOptions, ChipEnvVars.getJitFlagsOverride())
        .add(cache::KeyField::DeviceName, std::string_view(P.deviceName))
        .add(cache::KeyField::DriverVersion, uint64_t(P.driverVersion))
        .add(cache::KeyField::VendorId, uint64_t(P.vendorID))
        .add(cache::KeyField::DeviceId, uint64_t(P.deviceID))
        .add(cache::KeyField::LoaderDelta, cache::loaderDeltaDigest())
        .add(cache::KeyField::Environment,
             collectCompilerEnvironmentVariables());
    Key = KB.finish();
    Hit = cache::load(ChipEnvVars.getModuleCacheDir().value(), "vulkan", Key);
  }
  VkPipelineCacheCreateInfo Ci{};
  Ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  CacheKey_ = Key;
  if (Hit) {
    StoredCacheHash_ = hashBytes(Hit.data().data(), Hit.data().size());
    Ci.initialDataSize = Hit.data().size();
    Ci.pInitialData = Hit.data().data();
    if (vkCreatePipelineCache(Dev, &Ci, nullptr, &PipelineCache_) ==
        VK_SUCCESS) {
      // The driver may have ignored or compacted the data.
      vkGetPipelineCacheData(Dev, PipelineCache_, &StoredCacheSize_, nullptr);
      cache::logOutcome("vulkan", Key, cache::Outcome::Hit, "");
      return;
    }
    cache::logOutcome("vulkan", Key, cache::Outcome::Rejected,
                      "pipeline-cache");
    Ci.initialDataSize = 0;
    Ci.pInitialData = nullptr;
  }
  if (vkCreatePipelineCache(Dev, &Ci, nullptr, &PipelineCache_) != VK_SUCCESS)
    PipelineCache_ = VK_NULL_HANDLE;
}

/// Store the pipeline cache again whenever a new pipeline has grown it.
void CHIPModuleVulkan::storeModulePipelineCache() {
  if (CacheKey_.empty() || PipelineCache_ == VK_NULL_HANDLE)
    return;
  VkDevice Dev = ChipDevice_->getLogicalDevice();
  size_t Size = 0;
  std::vector<uint8_t> Data;
  if (vkGetPipelineCacheData(Dev, PipelineCache_, &Size, nullptr) ==
          VK_SUCCESS &&
      Size > StoredCacheSize_) {
    Data.resize(Size);
    if (vkGetPipelineCacheData(Dev, PipelineCache_, &Size, Data.data()) !=
        VK_SUCCESS)
      return;
    // The size can grow back to what is already on disk (RADV).
    size_t Hash = hashBytes(Data.data(), Size);
    if (Hash == StoredCacheHash_ ||
        chipstar::cache::store(ChipEnvVars.getModuleCacheDir().value(),
                               "vulkan", CacheKey_, Data.data(), Size)) {
      StoredCacheSize_ = Size;
      StoredCacheHash_ = Hash;
    }
  }
}

// Gives each ChipVulkanDynSharedName variable its own array type whose length
// is a new specialization constant, decorated SpecId and holding the size in
// bytes, divided by its element size, and fills StaticBytes with each entry point's other workgroup
// memory, PrivateBytes with its private arrays and structs and ElemBytes with
// its dynamic array's element size. Returns the largest element size, or 0 if
// the module has none.
static uint32_t
specializeDynamicShared(std::vector<uint32_t> &W,
                        std::unordered_map<std::string, uint32_t> &StaticBytes,
                        std::unordered_map<std::string, uint32_t> &ElemBytes,
                        std::unordered_map<std::string, uint32_t> &PrivateBytes,
                        uint32_t &SpecId) {
  std::unordered_map<uint32_t, std::string> Names;
  std::unordered_map<uint32_t, uint32_t> Pointee, Constants, ConstType, Size,
      Align, IntWidth;
  std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> Arrays;
  std::unordered_map<uint32_t, uint32_t> DynPtrs; // pointer type -> new one
  std::unordered_map<uint32_t, uint32_t> SharedVars; // static var -> bytes
  std::unordered_map<uint32_t, uint32_t> DynVars;    // var -> element bytes
  std::vector<std::pair<std::string, std::vector<uint32_t>>> Entries;
  std::vector<uint32_t> EntryFns;
  std::unordered_set<uint32_t> Aggregates;
  std::unordered_map<uint32_t, uint32_t> FnPrivate; // function -> bytes
  std::unordered_map<uint32_t, std::vector<uint32_t>> Callees;
  uint32_t Fn = 0;
  auto Valid = [&](size_t I) {
    return (W[I] >> 16) != 0 && I + (W[I] >> 16) <= W.size();
  };
  if (W.size() < 5)
    return 0;
  SpecId = 3; // 0, 1, 2 are the workgroup size.
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    if (!Valid(I))
      return 0;
    uint32_t Op = W[I] & 0xffff, Wc = W[I] >> 16;
    const uint32_t *A = &W[I + 1];
    if (Op == 15 /*OpEntryPoint*/ && Wc >= 4) {
      std::string Name(reinterpret_cast<const char *>(&A[2]),
                       strnlen(reinterpret_cast<const char *>(&A[2]),
                               (Wc - 3) * 4));
      size_t Words = Name.size() / 4 + 1;
      Entries.push_back({Name, std::vector<uint32_t>(A + 2 + Words, A + Wc - 1)});
      EntryFns.push_back(A[1]);
    } else if (Op == 5 /*OpName*/ && Wc >= 3)
      Names[A[0]] = std::string(reinterpret_cast<const char *>(&A[1]),
                                strnlen(reinterpret_cast<const char *>(&A[1]),
                                        (Wc - 2) * 4));
    else if (Op == 71 /*OpDecorate*/ && Wc >= 4 && A[1] == 1 /*SpecId*/)
      SpecId = std::max(SpecId, A[2] + 1);
    else if ((Op == 21 /*OpTypeInt*/ || Op == 22 /*OpTypeFloat*/) && Wc >= 3) {
      Size[A[0]] = Align[A[0]] = A[1] / 8;
      if (Op == 21)
        IntWidth[A[0]] = A[1];
    }
    else if (Op == 23 /*OpTypeVector*/ && Wc >= 4) {
      Size[A[0]] = Size[A[1]] * A[2];
      Align[A[0]] = Size[A[1]] * (A[2] == 3 ? 4 : A[2]);
    } else if (Op == 28 /*OpTypeArray*/ && Wc >= 4) {
      Arrays[A[0]] = {A[1], A[2]};
      Aggregates.insert(A[0]);
      uint32_t EA = std::max(Align[A[1]], 1u);
      Size[A[0]] = (Size[A[1]] + EA - 1) / EA * EA * Constants[A[2]];
      Align[A[0]] = EA;
    } else if (Op == 30 /*OpTypeStruct*/) { // Natural alignment.
      Aggregates.insert(A[0]);
      uint32_t &S = Size[A[0]], &Al = Align[A[0]];
      Al = 1;
      for (uint32_t M = 1; M + 1 < Wc; ++M) {
        uint32_t MA = std::max(Align[A[M]], 1u);
        S = (S + MA - 1) / MA * MA + Size[A[M]];
        Al = std::max(Al, MA);
      }
      S = (S + Al - 1) / Al * Al;
    }
    else if (Op == 32 /*OpTypePointer*/ && Wc >= 4)
      Pointee[A[0]] = A[2];
    else if (Op == 43 /*OpConstant*/ && Wc >= 4) {
      Constants[A[1]] = A[2];
      ConstType[A[1]] = A[0];
    } else if (Op == 54 /*OpFunction*/ && Wc >= 5) {
      Fn = A[1];
    } else if (Op == 57 /*OpFunctionCall*/ && Wc >= 4) {
      Callees[Fn].push_back(A[2]);
    } else if (Op == 59 /*OpVariable*/ && Wc >= 4 && A[2] == 7 /*Function*/) {
      if (Aggregates.count(Pointee[A[0]]))
        FnPrivate[Fn] += Size[Pointee[A[0]]];
    } else if (Op == 59 /*OpVariable*/ && Wc >= 4 && A[2] == 4 /*Workgroup*/) {
      auto Arr = Arrays.find(Pointee[A[0]]);
      if (Names[A[1]].rfind(ChipVulkanDynSharedName, 0) == 0 &&
          Arr != Arrays.end() &&
          IntWidth[ConstType[Arr->second.second]] == 32 &&
          Constants[Arr->second.second] != 0 &&
          ChipVulkanDynSharedBytes % Constants[Arr->second.second] == 0) {
        DynPtrs[A[0]] = 0;
        DynVars[A[1]] =
            ChipVulkanDynSharedBytes / Constants[Arr->second.second];
      } else // Rounded up: the driver may pad between variables.
        SharedVars[A[1]] = (Size[Pointee[A[0]]] + 15) / 16 * 16;
    }
  }
  for (auto &[Name, Interface] : Entries)
    for (uint32_t Id : Interface) {
      if (auto It = SharedVars.find(Id); It != SharedVars.end())
        StaticBytes[Name] += It->second;
      if (auto It = DynVars.find(Id); It != DynVars.end())
        ElemBytes[Name] = It->second;
    }
  for (size_t E = 0; E < Entries.size(); ++E) {
    std::vector<uint32_t> Reached{EntryFns[E]};
    std::unordered_set<uint32_t> Seen{EntryFns[E]};
    for (size_t I = 0; I < Reached.size(); ++I) {
      PrivateBytes[Entries[E].first] += FnPrivate[Reached[I]];
      for (uint32_t Callee : Callees[Reached[I]])
        if (Seen.insert(Callee).second)
          Reached.push_back(Callee);
    }
  }
  if (DynPtrs.empty())
    return 0;

  std::vector<uint32_t> Out(W.begin(), W.begin() + 5);
  uint32_t Bound = W[3], Bytes = Bound++, MaxElem = 0;
  bool Decorated = false;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, Wc = W[I] >> 16;
    // First annotation, type, constant or global variable.
    bool Section = (Op >= 71 && Op <= 75) || Op == 332 ||
                   (Op >= 19 && Op <= 52) || Op == 59;
    if (Section && !Decorated) {
      Out.insert(Out.end(), {(4u << 16) | 71, Bytes, 1 /*SpecId*/, SpecId});
      Decorated = true;
    }
    std::vector<uint32_t> Inst(W.begin() + I, W.begin() + I + Wc);
    if (Op == 59 /*OpVariable*/ && DynPtrs.count(Inst[1]) &&
        Names[Inst[2]].rfind(ChipVulkanDynSharedName, 0) == 0)
      Inst[1] = DynPtrs[Inst[1]];
    Out.insert(Out.end(), Inst.begin(), Inst.end());
    auto Dyn = DynPtrs.find(Op == 32 /*OpTypePointer*/ ? Inst[1] : 0);
    if (Dyn == DynPtrs.end())
      continue;
    auto [Elem, LenId] = Arrays[Pointee[Inst[1]]];
    uint32_t UInt = ConstType[LenId];
    uint32_t ElemBytes = ChipVulkanDynSharedBytes / Constants[LenId];
    if (MaxElem == 0)
      Out.insert(Out.end(), {(4u << 16) | 50 /*OpSpecConstant*/, UInt, Bytes,
                             ChipVulkanDynSharedBytes});
    uint32_t Len = Bytes;
    if (ElemBytes != 1) {
      uint32_t ElemId = Bound++;
      Len = Bound++;
      Out.insert(Out.end(), {(4u << 16) | 43 /*OpConstant*/, UInt, ElemId,
                             ElemBytes, (6u << 16) | 52 /*OpSpecConstantOp*/,
                             UInt, Len, 134 /*OpUDiv*/, Bytes, ElemId});
    }
    uint32_t Arr = Bound++;
    Dyn->second = Bound++;
    Out.insert(Out.end(), {(4u << 16) | 28 /*OpTypeArray*/, Arr, Elem, Len,
                           (4u << 16) | 32 /*OpTypePointer*/, Dyn->second,
                           4 /*Workgroup*/, Arr});
    MaxElem = std::max(MaxElem, ElemBytes);
  }
  if (MaxElem == 0)
    return 0;
  Out[3] = Bound;
  W = std::move(Out);
  return MaxElem;
}

// The interface variables of the entry points that synchronize nothing, i.e.
// reach no barrier, atomic or volatile access, and no other entry point uses.
static std::set<uint32_t>
findUnsynchronizedVariables(const std::vector<uint32_t> &W) {
  std::set<uint32_t> Syncing, Relaxed, Kept;
  std::map<uint32_t, std::set<uint32_t>> Callees;
  std::map<uint32_t, std::set<uint32_t>> Interface; // by entry function
  uint32_t Fn = 0;
  for (size_t I = 5; I < W.size() && (W[I] >> 16); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (Op == 15) { // OpEntryPoint: the ids follow the name.
      const char *Name = reinterpret_cast<const char *>(&W[I + 3]);
      for (size_t J = I + 4 + std::strlen(Name) / 4; J < I + N; J++)
        Interface[W[I + 2]].insert(W[J]);
    } else if (Op == 54) { // OpFunction
      Fn = W[I + 2];
    } else if (Op == 63 || Op == 64) { // OpCopyMemory[Sized]
      // An odd operand may be a Volatile mask; a false alarm only costs speed.
      for (size_t J = I + (Op == 63 ? 3 : 4); J < I + N; J++)
        if (W[J] & 1)
          Syncing.insert(Fn);
    } else if (Op == 57) { // OpFunctionCall
      Callees[Fn].insert(W[I + 3]);
    } else if (Op == 224 || Op == 225 ||             // barriers
               (Op >= 227 && Op <= 242) ||           // atomics
               Op == 318 || Op == 319 ||             // atomic flags
               Op == 5614 || Op == 5615 || Op == 6035 || // float atomics
               (Op == 61 && N > 4 && (W[I + 4] & 1)) ||  // volatile OpLoad
               (Op == 62 && N > 3 && (W[I + 3] & 1))) {  // volatile OpStore
      Syncing.insert(Fn);
    }
  }
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (auto &[Caller, Called] : Callees)
      for (uint32_t C : Called)
        if (Syncing.count(C))
          Changed |= Syncing.insert(Caller).second;
  }
  for (auto &[Entry, Ids] : Interface)
    (Syncing.count(Entry) ? Kept : Relaxed).insert(Ids.begin(), Ids.end());
  for (uint32_t Id : Kept)
    Relaxed.erase(Id);
  return Relaxed;
}

// Without the Vulkan memory model only Coherent accesses are made available
// and visible to other invocations, which __syncthreads needs for global memory.
static void decorateStorageBuffersCoherent(std::vector<uint32_t> &W) {
  std::vector<uint32_t> Deco;
  std::set<uint32_t> Private; // Private arrays' buffer; no one else sees it.
  std::set<uint32_t> Relaxed = findUnsynchronizedVariables(W);
  size_t After = 0;
  for (size_t I = 5; I < W.size();) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (Op == 5 && std::string_view(reinterpret_cast<const char *>(&W[I + 2]),
                                    (N - 2) * 4)
                           .find(ChipVulkanLocalMemPrefix) !=
                       std::string_view::npos) // OpName
      Private.insert(W[I + 1]);
    if (Op == 71 || Op == 72 || Op == 332) // OpDecorate, OpMemberDecorate, OpDecorateString
      After = I + N;
    if (Op == 59 && W[I + 3] == 12 && !Private.count(W[I + 2]) &&
        !Relaxed.count(W[I + 2])) // OpVariable StorageBuffer
      Deco.insert(Deco.end(), {(3u << 16) | 71, W[I + 2], 23}); // Coherent
    I += N;
  }
  if (After)
    W.insert(W.begin() + After, Deco.begin(), Deco.end());
}

// Coherent cannot decorate a raw pointer, so a volatile access through one goes
// through a block with a Coherent member.
static void makeVolatileAccessesCoherent(std::vector<uint32_t> &W) {
  std::map<uint32_t, uint32_t> Pointee; // PhysicalStorageBuffer pointer types
  std::map<uint32_t, uint32_t> TypeOf;  // values of those types
  std::set<uint32_t> Scalar;
  std::map<uint32_t, uint32_t> Block; // pointee -> pointer to its block
  std::vector<uint32_t> Out(W.begin(), W.begin() + 5), Deco, Types;
  uint32_t Bound = W[3], UInt = 0, Zero = 0;
  size_t DecoAt = 0, FnAt = 0;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (!N || I + N > W.size())
      return;
    if (Op == 71 || Op == 72 || Op == 332) // decorations
      DecoAt = Out.size() + N;
    if (Op == 21 && W[I + 2] == 32 && W[I + 3] == 0) // OpTypeInt
      UInt = W[I + 1];
    if (Op == 21 || Op == 22 || Op == 23) // OpTypeInt/Float/Vector
      Scalar.insert(W[I + 1]);
    if (Op == 32 && W[I + 2] == 5349 /*PhysicalStorageBuffer*/)
      Pointee[W[I + 1]] = W[I + 3];
    if (Op == 54 /*OpFunction*/ && !FnAt)
      FnAt = Out.size();
    // The instructions that can produce a pointer: result type, then result.
    if ((Op == 55 || Op == 57 || Op == 61 || Op == 65 || Op == 66 || Op == 67 ||
         Op == 70 || Op == 81 || Op == 83 || Op == 120 || Op == 124 || Op == 169 ||
         Op == 245) &&
        Pointee.count(W[I + 1]))
      TypeOf[W[I + 2]] = W[I + 1];
    size_t P = Op == 61 /*OpLoad*/ ? 3 : Op == 62 /*OpStore*/ ? 1 : 0;
    size_t Mask = Op == 61 ? 4 : 3;
    auto T = P && N > Mask && (W[I + Mask] & 1 /*Volatile*/)
                 ? TypeOf.find(W[I + P])
                 : TypeOf.end();
    size_t At = Out.size();
    if (T != TypeOf.end() && Scalar.count(Pointee[T->second])) {
      uint32_t &BlockPtr = Block[Pointee[T->second]];
      if (!BlockPtr) {
        if (!UInt) {
          UInt = Bound++;
          Types.insert(Types.end(), {(4u << 16) | 21, UInt, 32, 0});
        }
        if (!Zero) {
          Zero = Bound++;
          Types.insert(Types.end(), {(4u << 16) | 43, UInt, Zero, 0});
        }
        uint32_t St = Bound++;
        BlockPtr = Bound++;
        Types.insert(Types.end(),
                     {(3u << 16) | 30, St, Pointee[T->second], // OpTypeStruct
                      (4u << 16) | 32, BlockPtr, 5349, St});
        Deco.insert(Deco.end(), {(3u << 16) | 71, St, 2 /*Block*/,
                                 (5u << 16) | 72, St, 0, 35 /*Offset*/, 0,
                                 (4u << 16) | 72, St, 0, 23 /*Coherent*/});
      }
      uint32_t Cast = Bound++, Chain = Bound++;
      Out.insert(Out.end(), {(4u << 16) | 124, BlockPtr, Cast, W[I + P],
                             (5u << 16) | 65, T->second, Chain, Cast, Zero});
      At = Out.size();
      Out.insert(Out.end(), W.begin() + I, W.begin() + I + N);
      Out[At + P] = Chain;
      continue;
    }
    Out.insert(Out.end(), W.begin() + I, W.begin() + I + N);
  }
  if (Block.empty() || !DecoAt || !FnAt)
    return;
  Out[3] = Bound;
  Out.insert(Out.begin() + FnAt, Types.begin(), Types.end());
  Out.insert(Out.begin() + DecoAt, Deco.begin(), Deco.end());
  W = std::move(Out);
}

// OpReadClockKHR at Device scope: RADV's subgroup clock is 20 bits and wraps.
static void useDeviceClock(std::vector<uint32_t> &W) {
  uint32_t UInt = 0, One = 0;
  size_t FirstFn = W.size();
  for (size_t I = 5; I < W.size();) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (Op == 21 && N == 4 && W[I + 2] == 32 && W[I + 3] == 0 && !UInt)
      UInt = W[I + 1];
    if (Op == 43 && N == 4 && W[I + 1] == UInt && W[I + 3] == 1 && !One)
      One = W[I + 2];
    if (Op == 54 && FirstFn == W.size())
      FirstFn = I;
    I += N;
  }
  bool Any = false;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16)
    Any |= (W[I] & 0xffff) == 5056;
  if (!Any || !UInt)
    return;
  if (!One) {
    One = W[3]++;
    W.insert(W.begin() + FirstFn, {(4u << 16) | 43, UInt, One, 1});
  }
  for (size_t I = 5; I < W.size(); I += W[I] >> 16)
    if ((W[I] & 0xffff) == 5056)
      W[I + 3] = One;
}

// Replaces a storage buffer OpAtomicFAddEXT the device cannot run (RADV on the
// W6400 has no shaderBufferFloat32AtomicAdd) by a compare-and-swap loop on an
// Aliased unsigned view of the same binding, which Vulkan allows for variables
// sharing a set and binding. An atomic whose result is unused adds once per
// subgroup for the lanes sharing the first lane's index (one CAS loop, not N).
// A 64-bit integer atomic the device cannot run (no Apple GPU has them) becomes
// a load and a store holding a lock: the first word of a buffer the queue
// binds at LockBinding, which is set when any atomic took it.
static void lowerUnsupportedAtomics(std::vector<uint32_t> &W,
                                    const CHIPDeviceVulkan &Dev,
                                    int32_t &LockBinding) {
  using Inst = std::vector<uint32_t>;
  if (W.size() < 5)
    return;
  std::vector<Inst> In;
  for (size_t I = 5; I < W.size();) {
    uint32_t Wc = W[I] >> 16;
    if (!Wc || I + Wc > W.size())
      return;
    In.emplace_back(W.begin() + I, W.begin() + I + Wc);
    I += Wc;
  }
  auto Op = [](const Inst &X) { return X[0] & 0xffff; };
  auto Mk = [](uint32_t O, std::initializer_list<uint32_t> Args) {
    Inst X{0};
    X.insert(X.end(), Args);
    X[0] = (uint32_t(X.size()) << 16) | O;
    return X;
  };
  // Definitions of the ids the lowering looks through.
  std::unordered_map<uint32_t, size_t> Def;
  auto DefOf = [&](uint32_t Id) -> const Inst * {
    auto It = Def.find(Id);
    return It == Def.end() ? nullptr : &In[It->second];
  };
  // The buffer variable and float width of a lowerable atomic, or {0, 0}.
  auto Target = [&](const Inst &A) -> std::pair<uint32_t, uint32_t> {
    const Inst *RT = DefOf(A[1]), *Chain = DefOf(A[3]), *Sem = DefOf(A[5]);
    if (!RT || Op(*RT) != 22 || !Chain || (Op(*Chain) != 65 && Op(*Chain) != 66) ||
        Chain->size() != 6 || !Sem ||
        !(Op(*Sem) == 46 || (Op(*Sem) == 43 && (*Sem)[3] == 0)))
      return {0, 0};
    uint32_t Width = (*RT)[2];
    if (Dev.hasBufferFAdd(Width) || (Width == 64 && !Dev.hasBufferInt64Atomics()))
      return {0, 0};
    const Inst *Base = DefOf((*Chain)[3]);
    if (Base && Op(*Base) == 83)
      Base = DefOf((*Base)[3]);
    if (!Base || Op(*Base) != 59 || (*Base)[3] != 12 /*StorageBuffer*/)
      return {0, 0};
    const Inst *PT = DefOf((*Base)[1]);
    const Inst *ST = PT && Op(*PT) == 32 ? DefOf((*PT)[3]) : nullptr;
    const Inst *AT = ST && Op(*ST) == 30 && ST->size() == 3 ? DefOf((*ST)[2]) : nullptr;
    if (!AT || Op(*AT) != 29 || (*AT)[2] != A[1])
      return {0, 0};
    return {(*Base)[2], Width};
  };
  // 2 for a 64-bit integer atomic the device cannot run, 1 for one it can or
  // whose pointer is not understood, else 0.
  auto IntAtomic = [&](const Inst &A) {
    uint32_t O = Op(A);
    if (O < 227 || O > 242 || A.size() < 5)
      return 0;
    const Inst *P = DefOf(A[O == 228 ? 1 : 3]);
    const Inst *PT = P ? DefOf((*P)[1]) : nullptr;
    const Inst *T = O != 228              ? DefOf(A[1])
                    : PT && Op(*PT) == 32 ? DefOf((*PT)[3])
                                          : nullptr;
    if (!T && O == 228)
      return 1; // A store of unknown width.
    if (!T || Op(*T) != 21 || (*T)[2] != 64)
      return 0;
    const auto &Sg = Dev.getSubgroupProperties(); // The lock loop votes.
    if (!PT || Op(*PT) != 32 || ((*PT)[2] != 12 && (*PT)[2] != 4) ||
        !(Sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        !(Sg.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT))
      return 1;
    return ((*PT)[2] == 12 ? Dev.hasBufferInt64Atomics()
                           : Dev.hasSharedInt64Atomics())
               ? 1
               : 2;
  };
  constexpr uint32_t Locked = ~0u; // In Targets, for an integer atomic.
  std::vector<std::pair<uint32_t, uint32_t>> Targets;
  auto Index = [&] {
    Def.clear();
    for (size_t K = 0; K < In.size(); ++K) {
      uint32_t O = Op(In[K]);
      if ((O >= 19 && O <= 32) && In[K].size() > 1) // OpType*
        Def[In[K][1]] = K;
      else if ((O == 43 || O == 46 || O == 55 || O == 59 || O == 65 ||
                O == 66 || O == 67 || O == 70 || O == 83) && In[K].size() > 2)
        Def[In[K][2]] = K;
    }
    bool Any = false;
    Targets.assign(In.size(), {0, 0});
    for (size_t K = 0; K < In.size(); ++K)
      if (Op(In[K]) == 6035 && In[K].size() == 7)
        Any |= (Targets[K] = Target(In[K])).first != 0;
      else if (IntAtomic(In[K]) == 2)
        Any |= (Targets[K] = {Locked, 64}).first != 0;
    return Any;
  };
  if (!Index())
    return;

  uint32_t Next = W[3];
  std::unordered_map<uint32_t, uint32_t> Moved; // loop header -> its new body
  // A loop header holding an atomic becomes a pure header, its phis, merge
  // and a branch to a new block with the rest, so the atomic's block can split.
  {
    std::vector<Inst> Re;
    for (size_t K = 0; K < In.size();) {
      if (Op(In[K]) != 248) {
        Re.push_back(In[K++]);
        continue;
      }
      size_t End = K + 1;
      while (End < In.size() && Op(In[End]) != 248 && Op(In[End]) != 56)
        ++End;
      size_t Merge = 0, LastPhi = K, Atomic = 0;
      for (size_t J = K + 1; J < End; ++J) {
        if (Op(In[J]) == 246)
          Merge = J;
        if (Op(In[J]) == 245)
          LastPhi = J;
        if (Targets[J].first)
          Atomic = J;
      }
      if (!Merge || !Atomic) {
        Re.insert(Re.end(), In.begin() + K, In.begin() + End);
        K = End;
        continue;
      }
      uint32_t Body = Next++;
      Moved[In[K][1]] = Body;
      Re.insert(Re.end(), In.begin() + K, In.begin() + LastPhi + 1);
      Re.push_back(In[Merge]);
      Re.push_back(Mk(249, {Body}));
      Re.push_back(Mk(248, {Body}));
      for (size_t J = LastPhi + 1; J < End; ++J)
        if (J != Merge)
          Re.push_back(In[J]);
      K = End;
    }
    In = std::move(Re);
    Index();
  }
  std::vector<Inst> Types, Annots;
  auto FindType = [&](auto Pred) -> uint32_t {
    for (const Inst &X : In)
      if (Pred(X))
        return X[1];
    for (const Inst &X : Types)
      if (Pred(X))
        return X[1];
    return 0;
  };
  uint32_t Bool = FindType([&](const Inst &X) { return Op(X) == 20; });
  if (!Bool)
    Types.push_back(Mk(20, {Bool = Next++}));
  // Subgroup aggregation needs ballot and arithmetic in compute shaders.
  const auto &Sg = Dev.getSubgroupProperties();
  const bool CanAggregate =
      (Sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
      (Sg.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) &&
      (Sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
  std::unordered_map<uint32_t, uint32_t> Uses; // id -> operand occurrences
  if (CanAggregate)
    for (const Inst &X : In)
      for (size_t P = 1; P < X.size(); ++P)
        ++Uses[X[P]];
  auto Const = [&](uint32_t Ty, std::initializer_list<uint32_t> V) {
    for (const Inst &X : Types)
      if (Op(X) == 43 && X[1] == Ty && std::equal(X.begin() + 3, X.end(), V.begin(), V.end()))
        return X[2];
    for (const Inst &X : In)
      if (Op(X) == 43 && X[1] == Ty && std::equal(X.begin() + 3, X.end(), V.begin(), V.end()))
        return X[2];
    Inst C{0, Ty, Next++};
    C.insert(C.end(), V);
    C[0] = (uint32_t(C.size()) << 16) | 43;
    Types.push_back(C);
    return C[2];
  };
  // The type of an integer constant or of a value defined inside a function.
  auto TypeOf = [&](uint32_t Id) -> uint32_t {
    bool InFn = false;
    for (const Inst &X : In) {
      InFn |= Op(X) == 54;
      uint32_t O = Op(X);
      if (X.size() > 2 && X[2] == Id && DefOf(X[1]) &&
          Op(*DefOf(X[1])) >= 19 && Op(*DefOf(X[1])) <= 32 &&
          (InFn || O == 43 || O == 46))
        return X[1];
    }
    return 0;
  };
  bool Aggregated = false;
  struct View { uint32_t U, PtrU, PtrS; };
  std::unordered_map<uint32_t, View> Views; // by width
  auto ViewFor = [&](uint32_t Width) -> View & {
    auto It = Views.find(Width);
    if (It != Views.end())
      return It->second;
    View V{};
    V.U = FindType([&](const Inst &X) {
      return Op(X) == 21 && X[2] == Width && X[3] == 0;
    });
    if (!V.U)
      Types.push_back(Mk(21, {V.U = Next++, Width, 0}));
    uint32_t Arr = Next++, St = Next++;
    Types.push_back(Mk(29, {Arr, V.U}));
    Types.push_back(Mk(30, {St, Arr}));
    Annots.push_back(Mk(71, {Arr, 6 /*ArrayStride*/, Width / 8}));
    Annots.push_back(Mk(71, {St, 2 /*Block*/}));
    Annots.push_back(Mk(72, {St, 0, 35 /*Offset*/, 0}));
    Types.push_back(Mk(32, {V.PtrS = Next++, 12, St}));
    V.PtrU = FindType([&](const Inst &X) {
      return Op(X) == 32 && X[2] == 12 && X[3] == V.U;
    });
    if (!V.PtrU)
      Types.push_back(Mk(32, {V.PtrU = Next++, 12, V.U}));
    return Views[Width] = V;
  };
  std::unordered_map<uint64_t, uint32_t> Alias; // (var, width) -> alias var
  std::vector<std::pair<uint32_t, uint32_t>> AliasOf; // (var, alias)
  auto AliasFor = [&](uint32_t Var, uint32_t Width) {
    uint64_t Key = (uint64_t(Var) << 32) | Width;
    auto It = Alias.find(Key);
    if (It != Alias.end())
      return It->second;
    View &V = ViewFor(Width);
    uint32_t A = Next++;
    Types.push_back(Mk(59, {V.PtrS, A, 12}));
    for (const Inst &X : In)
      if (Op(X) == 71 && X.size() == 4 && X[1] == Var && (X[2] == 33 || X[2] == 34))
        Annots.push_back(Mk(71, {A, X[2], X[3]}));
    Annots.push_back(Mk(71, {A, 20 /*Aliased*/}));
    auto IsAliased = [&](const Inst &X) {
      return Op(X) == 71 && X.size() == 3 && X[1] == Var && X[2] == 20;
    };
    if (std::none_of(In.begin(), In.end(), IsAliased) &&
        std::none_of(Annots.begin(), Annots.end(), IsAliased))
      Annots.push_back(Mk(71, {Var, 20 /*Aliased*/}));
    AliasOf.emplace_back(Var, A);
    return Alias[Key] = A;
  };

  // Rewrite the atomics, splitting their blocks around the loop.
  static const std::unordered_set<uint32_t> Terminators = {
      249, 250, 251, 252, 253, 254, 255, 4416};
  std::vector<Inst> Out;
  std::unordered_map<uint32_t, uint32_t> Final; // block -> its last split part
  std::unordered_set<uint32_t> Ours;
  uint32_t Block = 0, Cur = 0;
  size_t FnStart = 0;
  bool Lowered32 = false, Lowered64 = false, Kept32 = false, Kept64 = false;
  bool KeptI64 = false;
  uint32_t LockVar = 0, LockPtr = 0, LockU = 0;
  uint32_t False = 0;
  std::unordered_map<uint32_t, uint32_t> Undefs; // by type
  for (size_t K = 0; K < In.size(); ++K) {
    const Inst &X = In[K];
    uint32_t O = Op(X);
    if (O == 54)
      FnStart = Out.size();
    if (O == 248)
      Block = Cur = X[1];
    bool Split = false;
    if (Targets[K].first) {
      Split = true; // No loop header after it in this block.
      for (size_t J = K + 1; J < In.size() && !Terminators.count(Op(In[J])); ++J)
        if (Op(In[J]) == 246)
          Split = false;
    }
    if (O == 6035)
      (X.size() == 7 && DefOf(X[1]) && (*DefOf(X[1]))[2] == 64
           ? (Split ? Lowered64 : Kept64)
           : (Split ? Lowered32 : Kept32)) = true;
    if (!Split) {
      KeptI64 |= IntAtomic(X) != 0;
      Out.push_back(X);
      if (Terminators.count(O) && Block)
        Final[Block] = Cur;
      if (O == 56) { // Retarget phis that named a split block.
        for (size_t J = FnStart; J < Out.size(); ++J)
          if (Op(Out[J]) == 245 && !Ours.count(Out[J][2]))
            for (size_t P = 4; P < Out[J].size(); P += 2) {
              // A split header's successors follow from its body.
              auto Mv = Moved.find(Out[J][P]);
              uint32_t From = Mv != Moved.end() ? Mv->second : Out[J][P];
              if (auto F = Final.find(From); F != Final.end())
                Out[J][P] = F->second;
            }
        Final.clear();
      }
      continue;
    }
    auto [Var, Width] = Targets[K];
    if (Var == Locked) {
      if (!LockVar) {
        LockBinding = 0;
        for (const Inst &D : In)
          if (Op(D) == 71 && D.size() == 4 && D[2] == 33 /*Binding*/)
            LockBinding = std::max<int32_t>(LockBinding, D[3] + 1);
        LockU = FindType([&](const Inst &T) {
          return Op(T) == 21 && T[2] == 32 && T[3] == 0;
        });
        if (!LockU)
          Types.push_back(Mk(21, {LockU = Next++, 32, 0}));
        uint32_t St = Next++, PtrS = Next++;
        Types.push_back(Mk(30, {St, LockU}));
        Annots.push_back(Mk(71, {St, 2 /*Block*/}));
        Annots.push_back(Mk(72, {St, 0, 35 /*Offset*/, 0}));
        Types.push_back(Mk(32, {PtrS, 12, St}));
        LockPtr = FindType([&](const Inst &T) {
          return Op(T) == 32 && T[2] == 12 && T[3] == LockU;
        });
        if (!LockPtr)
          Types.push_back(Mk(32, {LockPtr = Next++, 12, LockU}));
        Types.push_back(Mk(59, {PtrS, LockVar = Next++, 12}));
        Annots.push_back(Mk(71, {LockVar, 34 /*DescriptorSet*/, 0}));
        Annots.push_back(Mk(71, {LockVar, 33, uint32_t(LockBinding)}));
        Types.push_back(Mk(42, {Bool, False = Next++}));
      }
      const bool Store = O == 228;
      uint32_t Ptr = X[Store ? 1 : 3];
      uint32_t T = Store ? (*DefOf((*DefOf(Ptr))[1]))[3] : X[1];
      // One is also the Device scope; the others are Acquire and Release
      // with UniformMemory | WorkgroupMemory, ordering the load and store.
      uint32_t Zero = Const(LockU, {0}), One = Const(LockU, {1}),
               Acq = Const(LockU, {0x142}), Rel = Const(LockU, {0x144});
      uint32_t &Undef = Undefs[T];
      if (!Undef)
        Types.push_back(Mk(1, {T, Undef = Next++}));
      // Every lane of the subgroup stays in the loop until all are done: one
      // that left holding the lock would wait there for those still trying.
      uint32_t LP = Next++, H = Next++, Done = Next++, Acc = Next++,
               B = Next++, Try = Next++, Got = Next++, Free = Next++,
               Crit = Next++, J2 = Next++, Res2 = Next++, J = Next++,
               Res = Store ? Next++ : X[2], Done1 = Next++, C = Next++,
               Left = Next++, Any = Next++, M = Next++, Old = Next++, New = 0;
      Ours.insert({Done, Acc});
      Out.push_back(Mk(65, {LockPtr, LP, LockVar, Zero}));
      Out.push_back(Mk(249, {H}));
      Out.push_back(Mk(248, {H}));
      Out.push_back(Mk(245, {Bool, Done, False, Cur, Done1, C}));
      Out.push_back(Mk(245, {T, Acc, Undef, Cur, Res, C}));
      Out.push_back(Mk(246, {M, C, 0}));
      Out.push_back(Mk(249, {B}));
      Out.push_back(Mk(248, {B}));
      Out.push_back(Mk(247, {J, 0}));
      Out.push_back(Mk(250, {Done, J, Try}));
      Out.push_back(Mk(248, {Try}));
      Out.push_back(Mk(229, {LockU, Got, LP, One, Acq, One}));
      Out.push_back(Mk(170, {Bool, Free, Got, Zero}));
      Out.push_back(Mk(247, {J2, 0}));
      Out.push_back(Mk(250, {Free, Crit, J2}));
      Out.push_back(Mk(248, {Crit}));
      Out.push_back(Mk(61, {T, Old, Ptr}));
      auto Emit = [&](uint32_t Opc, uint32_t Ty, uint32_t L, uint32_t R) {
        Out.push_back(Mk(Opc, {Ty, Next, L, R}));
        return Next++;
      };
      if (Store || O == 229)
        New = X[Store ? 4 : 6];
      else if (O == 230 || O == 231) {
        uint32_t Eq = Emit(170, Bool, Old, X[8]);
        Out.push_back(Mk(169, {T, New = Next++, Eq, X[7], Old}));
      } else if (O == 232 || O == 233)
        New = Emit(O == 232 ? 128 : 130, T, Old, Const(T, {1, 0}));
      else if (O >= 236 && O <= 239) { // SMin, UMin, SMax, UMax
        static const uint32_t Cmp[] = {177, 176, 173, 172};
        uint32_t Take = Emit(Cmp[O - 236], Bool, X[6], Old);
        Out.push_back(Mk(169, {T, New = Next++, Take, X[6], Old}));
      } else if (O != 227) { // IAdd, ISub, And, Or, Xor
        static const uint32_t Bin[] = {128, 130, 0, 0, 0, 0, 199, 197, 198};
        New = Emit(Bin[O - 234], T, Old, X[6]);
      }
      if (New)
        Out.push_back(Mk(62, {Ptr, New}));
      Out.push_back(Mk(228, {LP, One, Rel, Zero}));
      Out.push_back(Mk(249, {J2}));
      Out.push_back(Mk(248, {J2}));
      // The result is the value this lane read holding the lock.
      Out.push_back(Mk(245, {T, Res2, Old, Crit, Acc, Try}));
      Out.push_back(Mk(249, {J}));
      Out.push_back(Mk(248, {J}));
      Out.push_back(Mk(245, {T, Res, Res2, J2, Acc, B}));
      Out.push_back(Mk(245, {Bool, Done1, Free, J2, Done, B}));
      Out.push_back(Mk(249, {C}));
      Out.push_back(Mk(248, {C}));
      Out.push_back(Mk(168, {Bool, Left, Done1}));
      Out.push_back(Mk(335, {Bool, Any, Const(LockU, {3 /*Subgroup*/}), Left}));
      Out.push_back(Mk(250, {Any, H, M}));
      Out.push_back(Mk(248, {M}));
      Cur = M;
      continue;
    }
    View &V = ViewFor(Width);
    uint32_t A = AliasFor(Var, Width);
    const Inst &Chain = *DefOf(X[3]);
    uint32_t RT = X[1], Res = X[2], Scope = X[4], Sem = X[5], Val = X[6];
    uint32_t Pu = Next++, Init = Next++, H = Next++, Body = Next++, C = Next++,
             M = Next++, Phi = Next++, F = Next++, NF = Next++, NU = Next++,
             Old = Next++, Eq = Next++;
    Ours.insert(Phi);
    uint32_t Add = Val, Pred = Cur, Mrg = 0, KTy = 0;
    if (CanAggregate && Uses[Res] == 1 && (KTy = TypeOf(Chain[5])) &&
        ((*DefOf(KTy))[2] == 32 || Dev.hasSubgroupExtendedTypes()) &&
        // Without shaderFloat64 doubles are outside what the driver must run;
        // ANV, which lowers them in software, gets this sum wrong.
        (Width == 32 || Dev.getFeatures().shaderFloat64)) {
      // Lanes sharing the first lane's index sum into the elected lane's add.
      Aggregated = true;
      uint32_t U32 = FindType([&](const Inst &T) {
        return Op(T) == 21 && T[2] == 32 && T[3] == 0;
      });
      if (!U32)
        Types.push_back(Mk(21, {U32 = Next++, 32, 0}));
      uint32_t Sg = Const(U32, {3 /*Subgroup*/});
      uint32_t Zero = Width == 64 ? Const(RT, {0, 0x80000000u}) : Const(RT, {0x80000000u});
      uint32_t First = Next++, Same = Next++, Part = Next++, Sum = Next++,
               Lead = Next++, NotSame = Next++, Do = Next++, Ent = Next++;
      Add = Next++;
      Mrg = Next++;
      Out.push_back(Mk(338, {KTy, First, Sg, Chain[5]}));
      Out.push_back(Mk(170, {Bool, Same, Chain[5], First}));
      Out.push_back(Mk(169, {RT, Part, Same, Val, Zero}));
      Out.push_back(Mk(350, {RT, Sum, Sg, 0 /*Reduce*/, Part}));
      Out.push_back(Mk(333, {Bool, Lead, Sg}));
      Out.push_back(Mk(169, {RT, Add, Same, Sum, Val}));
      Out.push_back(Mk(168, {Bool, NotSame, Same}));
      Out.push_back(Mk(166, {Bool, Do, Lead, NotSame}));
      Out.push_back(Mk(247, {Mrg, 0}));
      Out.push_back(Mk(250, {Do, Ent, Mrg}));
      Out.push_back(Mk(248, {Ent}));
      Pred = Ent;
    }
    Out.push_back(Mk(65, {V.PtrU, Pu, A, Chain[4], Chain[5]}));
    Out.push_back(Mk(227, {V.U, Init, Pu, Scope, Sem}));
    Out.push_back(Mk(249, {H}));
    Out.push_back(Mk(248, {H}));
    Out.push_back(Mk(245, {V.U, Phi, Init, Pred, Old, C}));
    Out.push_back(Mk(246, {M, C, 0}));
    Out.push_back(Mk(249, {Body}));
    Out.push_back(Mk(248, {Body}));
    Out.push_back(Mk(124, {RT, F, Phi}));
    Out.push_back(Mk(129, {RT, NF, F, Add}));
    Out.push_back(Mk(124, {V.U, NU, NF}));
    Out.push_back(Mk(230, {V.U, Old, Pu, Scope, Sem, Sem, NU, Phi}));
    Out.push_back(Mk(170, {Bool, Eq, Old, Phi}));
    Out.push_back(Mk(250, {Eq, M, C}));
    Out.push_back(Mk(248, {C}));
    Out.push_back(Mk(249, {H}));
    Out.push_back(Mk(248, {M}));
    if (Mrg) {
      Out.push_back(Mk(249, {Mrg}));
      Out.push_back(Mk(248, {Mrg}));
      Cur = Mrg;
      continue;
    }
    Out.push_back(Mk(124, {RT, Res, Old}));
    Cur = M;
  }

  // Capabilities: drop float add ones nothing uses, add 64-bit atomics.
  auto IsExt = [](const Inst &X) {
    static const char Name[] = "SPV_EXT_shader_atomic_float_add";
    return (X[0] & 0xffff) == 10 && X.size() >= 2 &&
           !std::strncmp(reinterpret_cast<const char *>(&X[1]), Name, sizeof(Name));
  };
  std::vector<Inst> Final2;
  bool HasI64Atomics = false;
  for (const Inst &X : Out) {
    uint32_t O = Op(X);
    if (O == 17 && ((X[1] == 6033 && !Kept32) || (X[1] == 6034 && !Kept64)))
      continue;
    if (IsExt(X) && !Kept32 && !Kept64)
      continue;
    HasI64Atomics |= O == 17 && X[1] == 12;
    if (O == 17 && X[1] == 12 && LockVar && !KeptI64 && !Lowered64)
      continue;
    Final2.push_back(X);
  }
  for (Inst &X : Final2)
    if (LockVar && Op(X) == 15) {
      X.push_back(LockVar);
      X[0] = (uint32_t(X.size()) << 16) | 15;
    }
  for (Inst &X : Final2) // Every entry point using a buffer lists its aliases.
    for (auto [Var, A] : AliasOf)
      if (Op(X) == 15 && std::find(X.begin() + 3, X.end(), Var) != X.end()) {
        X.push_back(A);
        X[0] = (uint32_t(X.size()) << 16) | 15;
      }
  if (Lowered64 && !HasI64Atomics)
    Final2.insert(Final2.begin(), Mk(17, {12 /*Int64Atomics*/}));
  // GroupNonUniform{,Vote,Arithmetic,Ballot}
  for (uint32_t Cap : {61u, 62u, 63u, 64u})
    if (((Aggregated && Cap != 62) || (LockVar && Cap < 63)) &&
        std::none_of(Final2.begin(), Final2.end(), [&](const Inst &X) {
          return Op(X) == 17 && X[1] == Cap;
        }))
      Final2.insert(Final2.begin(), Mk(17, {Cap}));
  // Annotations go after the last existing one, types and the aliases before
  // the first function.
  size_t LastAnnot = 0, FirstFn = Final2.size();
  for (size_t K = 0; K < Final2.size(); ++K) {
    uint32_t O = Op(Final2[K]);
    if (O == 71 || O == 72)
      LastAnnot = K + 1;
    if (O == 54 && FirstFn == Final2.size())
      FirstFn = K;
  }
  Final2.insert(Final2.begin() + FirstFn, Types.begin(), Types.end());
  Final2.insert(Final2.begin() + LastAnnot, Annots.begin(), Annots.end());
  std::vector<uint32_t> R(W.begin(), W.begin() + 5);
  R[3] = Next;
  for (const Inst &X : Final2)
    R.insert(R.end(), X.begin(), X.end());
  W = std::move(R);
}

// Passes every address a kernel reads through to a function that looks it up
// in the device's sorted host range table, so host-visible memory, whose HIP
// pointer is its host mapping, is read at its device address. Root is the
// device address of the table's device address.
static void translateHostAddresses(std::vector<uint32_t> &W, uint64_t Root) {
  uint32_t ULong = 0, Bool = 0, FnTy = 0, Cur = 0;
  size_t FirstFn = 0;
  std::set<uint32_t> Users; // functions with an OpConvertUToPtr
  size_t Uses = 0;
  for (size_t I = 5; I < W.size() && (W[I] >> 16); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (Op == 21 && N == 4 && W[I + 2] == 64 && W[I + 3] == 0)
      ULong = W[I + 1];
    else if (Op == 20)
      Bool = W[I + 1];
    else if (Op == 33 && N == 7 && ULong &&
             std::all_of(&W[I + 2], &W[I + 7],
                         [&](uint32_t T) { return T == ULong; }))
      FnTy = W[I + 1];
    else if (Op == 54) {
      Cur = W[I + 2];
      if (!FirstFn)
        FirstFn = I;
    } else if (Op == 120 /*OpConvertUToPtr*/ && N == 4) {
      Users.insert(Cur);
      ++Uses;
    }
  }
  if (Users.empty() || !ULong)
    return;
  uint32_t Next = W[3];
  std::vector<uint32_t> Out(W.begin(), W.begin() + FirstFn);
  auto Emit = [&](uint32_t Op, std::initializer_list<uint32_t> Args) {
    Out.push_back((uint32_t(Args.size() + 1) << 16) | Op);
    Out.insert(Out.end(), Args);
  };
  auto Id = [&] { return Next++; };
  auto Const = [&](uint64_t V) {
    Emit(43, {ULong, Next, uint32_t(V), uint32_t(V >> 32)});
    return Next++;
  };
  if (!Bool)
    Emit(20, {Bool = Id()});
  if (!FnTy)
    Emit(33, {FnTy = Id(), ULong, ULong, ULong, ULong, ULong});
  const uint32_t Ptr = Id(), Fn = Id();
  Emit(32, {Ptr, 5349 /*PhysicalStorageBuffer*/, ULong});
  const uint32_t CRoot = Const(Root), C0 = Const(0), C1 = Const(1),
                 C8 = Const(8), C16 = Const(16), C24 = Const(24);
  auto Load = [&](uint32_t Addr) {
    uint32_t P = Id(), V = Id();
    Emit(120, {Ptr, P, Addr});
    Emit(61, {ULong, V, P, 2 /*Aligned*/, 8});
    return V;
  };
  auto Bin = [&](uint32_t Op, uint32_t Ty, uint32_t A, uint32_t B) {
    uint32_t R = Id();
    Emit(Op, {Ty, R, A, B});
    return R;
  };
  // A using function reads the table's address and bounds once, on entry.
  uint32_t Tab = 0, Low = 0, Span = 0;
  bool AtEntry = false;
  for (size_t I = FirstFn; I < W.size() && (W[I] >> 16); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (AtEntry && Op != 59 /*OpVariable*/ && Op != 8 /*OpLine*/ &&
        Op != 317 /*OpNoLine*/) {
      Tab = Load(CRoot);
      Low = Load(Tab);
      Span = Load(Bin(128 /*OpIAdd*/, ULong, Tab, C8));
      AtEntry = false;
    }
    if (Op == 120 && N == 4) {
      Emit(57 /*OpFunctionCall*/,
           {ULong, Next, Fn, W[I + 3], Low, Span, Tab});
      Emit(120, {W[I + 1], W[I + 2], Next++});
      continue;
    }
    Out.insert(Out.end(), W.begin() + I, W.begin() + I + N);
    if (Op == 54)
      Cur = W[I + 2];
    else if (Op == 248 /*OpLabel*/ && Users.count(Cur)) {
      AtEntry = true;
      Users.erase(Cur);
    }
  }
  const uint32_t Addr = Id(), PLow = Id(), PSpan = Id(), PTab = Id(),
                 Entry = Id(),
                 Slow = Id(), Head = Id(), Body = Id(), Merge = Id(),
                 Join = Id(), Lo = Id(), Lo1 = Id(), Hi = Id(), Hi1 = Id();
  // NVIDIA takes minutes to inline thousands of calls; a call costs run time.
  Emit(54, {ULong, Fn, Uses > 1000 ? 2u /*DontInline*/ : 0u, FnTy});
  Emit(55, {ULong, Addr});
  Emit(55, {ULong, PLow});
  Emit(55, {ULong, PSpan});
  Emit(55, {ULong, PTab});
  Emit(248, {Entry});
  uint32_t Outside = Bin(174 /*OpUGreaterThanEqual*/, Bool,
                         Bin(130 /*OpISub*/, ULong, Addr, PLow), PSpan);
  Emit(247 /*OpSelectionMerge*/, {Join, 0});
  Emit(250, {Outside, Join, Slow});
  Emit(248, {Slow});
  uint32_t Count = Load(Bin(128, ULong, PTab, C16));
  uint32_t First = Bin(128, ULong, PTab, C24);
  Emit(249, {Head});
  // Lo ends as the number of entries that start at or below the address.
  Emit(248, {Head});
  Emit(245, {ULong, Lo, C0, Slow, Lo1, Body});
  Emit(245, {ULong, Hi, Count, Slow, Hi1, Body});
  uint32_t More = Bin(176 /*OpULessThan*/, Bool, Lo, Hi);
  Emit(246, {Merge, Body, 0});
  Emit(250, {More, Body, Merge});
  Emit(248, {Body});
  uint32_t Mid = Bin(194 /*OpShiftRightLogical*/, ULong,
                     Bin(128, ULong, Lo, Hi), C1);
  uint32_t Below = Bin(
      178 /*OpULessThanEqual*/, Bool,
      Load(Bin(128, ULong, First, Bin(132, ULong, Mid, C24))), Addr);
  Emit(169, {ULong, Lo1, Below, Bin(128, ULong, Mid, C1), Lo});
  Emit(169, {ULong, Hi1, Below, Hi, Mid});
  Emit(249, {Head});
  // Inside the span Lo is at least 1.
  Emit(248, {Merge});
  uint32_t At = Bin(128, ULong, First,
                    Bin(132, ULong, Bin(130, ULong, Lo, C1), C24));
  uint32_t Base = Load(At), Size = Load(Bin(128, ULong, At, C8)),
           Delta = Load(Bin(128, ULong, At, C16));
  uint32_t Inside = Bin(176, Bool, Bin(130, ULong, Addr, Base), Size);
  uint32_t Moved = Id(), Res = Id();
  Emit(169, {ULong, Moved, Inside, Bin(128, ULong, Addr, Delta), Addr});
  Emit(249, {Join});
  Emit(248, {Join});
  Emit(245, {ULong, Res, Addr, Entry, Moved, Merge});
  Emit(254, {Res});
  Emit(56, {});
  Out[3] = Next;
  W = std::move(Out);
}

// Vulkan has no Linkage capability; the SPIR-V backend still exports helpers it
// emits (spirv.llvm_bswap_i32), and nothing links against a loaded module.
static void dropExportLinkage(std::vector<uint32_t> &W) {
  std::vector<uint32_t> Out(W.begin(), W.begin() + std::min<size_t>(5, W.size()));
  bool Import = false;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16)
    if ((W[I] >> 16) == 0 || I + (W[I] >> 16) > W.size())
      return;
    else if ((W[I] & 0xffff) == 71 && W[I + 2] == 41 && // LinkageAttributes
             W[I + (W[I] >> 16) - 1] != 0)              // not Export
      Import = true;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, Wc = W[I] >> 16;
    if ((Op == 71 && W[I + 2] == 41) || (Op == 17 && Wc == 2 && W[I + 1] == 5))
      if (!Import)
        continue;
    Out.insert(Out.end(), W.begin() + I, W.begin() + I + Wc);
  }
  W = std::move(Out);
}

// Without NoContraction a driver may rearrange floating-point arithmetic,
// for example a + b - a into b.
static void addNoContraction(std::vector<uint32_t> &W) {
  std::vector<uint32_t> Decos;
  size_t At = 0;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Len = W[I] >> 16, Op = W[I] & 0xffff;
    if (!Len || I + Len > W.size())
      return;
    // FPFastMathMode states the flags itself and excludes NoContraction.
    if (Op == 17 /*OpCapability*/ && W[I + 1] == 6029 /*FloatControls2*/)
      return;
    if (!At && Op == 71 /*OpDecorate*/)
      At = I;
    // OpFNegate, OpFAdd, OpFSub, OpFMul, OpFDiv, OpFRem, OpFMod.
    if (Op == 127 || Op == 129 || Op == 131 || Op == 133 || Op == 136 ||
        Op == 140 || Op == 141)
      Decos.insert(Decos.end(),
                   {(3u << 16) | 71, W[I + 2], 42u /*NoContraction*/});
  }
  if (At)
    W.insert(W.begin() + At, Decos.begin(), Decos.end());
}

// Removes the float-controls execution modes the device does not support,
// which must not be used (VUID-RuntimeSpirv-shaderDenormPreserveFloat32-06297).
static void
dropUnsupportedFloatModes(std::vector<uint32_t> &W,
                          const VkPhysicalDeviceFloatControlsProperties &P) {
  const std::unordered_map<uint32_t, std::array<VkBool32, 3>> Modes = {
      {4459 /*DenormPreserve*/,
       {P.shaderDenormPreserveFloat16, P.shaderDenormPreserveFloat32,
        P.shaderDenormPreserveFloat64}},
      {4460 /*DenormFlushToZero*/,
       {P.shaderDenormFlushToZeroFloat16, P.shaderDenormFlushToZeroFloat32,
        P.shaderDenormFlushToZeroFloat64}},
      {4461 /*SignedZeroInfNanPreserve*/,
       {P.shaderSignedZeroInfNanPreserveFloat16,
        P.shaderSignedZeroInfNanPreserveFloat32,
        P.shaderSignedZeroInfNanPreserveFloat64}}};
  auto Dropped = [&](size_t I) {
    auto M = (W[I] >> 16) == 4 && (W[I] & 0xffff) == 16 /*OpExecutionMode*/
                 ? Modes.find(W[I + 2])
                 : Modes.end();
    uint32_t Width = M != Modes.end() ? W[I + 3] : 0;
    return M != Modes.end() && (Width == 16 || Width == 32 || Width == 64) &&
           !M->second[Width == 16 ? 0 : Width == 32 ? 1 : 2];
  };
  // Each mode's capability is the mode's value plus 5.
  std::unordered_set<uint32_t> KeptCaps;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    if ((W[I] >> 16) == 0 || I + (W[I] >> 16) > W.size())
      return;
    if ((W[I] & 0xffff) == 16 && (W[I] >> 16) >= 3 && !Dropped(I))
      KeptCaps.insert(W[I + 2] + 5);
  }
  std::vector<uint32_t> Out(W.begin(), W.begin() + std::min<size_t>(5, W.size()));
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, Wc = W[I] >> 16;
    bool UnusedCap = Op == 17 /*OpCapability*/ && Wc == 2 &&
                     Modes.count(W[I + 1] - 5) && !KeptCaps.count(W[I + 1]);
    if (Dropped(I) || UnusedCap)
      continue;
    Out.insert(Out.end(), W.begin() + I, W.begin() + I + Wc);
  }
  W = std::move(Out);
}

// The part of module W that entry point Name uses: NVIDIA compiles the whole
// shader module for every pipeline. A word equal to an id counts as a use.
static std::vector<uint32_t> pruneToEntry(const std::vector<uint32_t> &W,
                                          const std::string &Name) {
  const uint32_t Bound = W[3];
  std::vector<size_t> Def(Bound, 0);
  std::vector<uint8_t> Live(Bound, 0);
  std::vector<uint32_t> Work;
  auto Use = [&](size_t Begin, size_t End) {
    for (size_t K = Begin; K < End; ++K)
      if (W[K] < Bound && !Live[W[K]]) {
        Live[W[K]] = 1;
        Work.push_back(W[K]);
      }
  };
  // Word holding the result of a type, constant or variable, else 0.
  auto ResultAt = [](uint32_t Op) {
    if (Op >= 19 && Op < 39) // OpType*
      return 1;
    if (Op == 1 || (Op >= 41 && Op <= 52) || Op == 59)
      return 2;
    return 0;
  };
  uint32_t Entry = 0;
  bool InFunctions = false;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    if (!N || I + N > W.size())
      return W;
    if (Op == 15 /*OpEntryPoint*/ &&
        Name == reinterpret_cast<const char *>(&W[I + 3])) {
      Entry = W[I + 2];
      Use(I + 2, I + N);
    } else if (Op == 54 /*OpFunction*/) {
      InFunctions = true;
      Def[W[I + 2]] = I;
    } else if ((Op == 16 || Op == 331) && W[I + 1] == Entry) {
      Use(I + 3, I + N); // execution modes of the entry point
    } else if (Op == 71 && N == 4 && W[I + 2] == 11 /*BuiltIn*/ &&
               W[I + 3] == 25 /*WorkgroupSize*/) {
      Use(I + 1, I + 2);
    } else if (!InFunctions) {
      if (int At = ResultAt(Op))
        Def[W[I + At]] = I;
      else if (Op == 12 /*OpExtInst*/)
        Use(I + 1, I + N);
    }
  }
  if (!Entry)
    return W;
  while (!Work.empty()) {
    size_t I = Def[Work.back()];
    Work.pop_back();
    if (!I)
      continue;
    if ((W[I] & 0xffff) != 54) {
      Use(I + 1, I + (W[I] >> 16));
      continue;
    }
    for (; I < W.size(); I += W[I] >> 16) {
      Use(I + 1, I + (W[I] >> 16));
      if ((W[I] & 0xffff) == 56 /*OpFunctionEnd*/)
        break;
    }
  }
  std::vector<uint32_t> Out(W.begin(), W.begin() + 5);
  bool Skip = false;
  InFunctions = false;
  for (size_t I = 5; I < W.size(); I += W[I] >> 16) {
    uint32_t Op = W[I] & 0xffff, N = W[I] >> 16;
    bool Keep = true;
    if (Op == 54) {
      InFunctions = true;
      Skip = !Live[W[I + 2]];
    }
    if (Skip) {
      Skip = Op != 56;
      continue;
    }
    if (Op == 15)
      Keep = W[I + 2] == Entry;
    else if (Op == 16 || Op == 331)
      Keep = W[I + 1] == Entry;
    else if (Op == 5 /*OpName*/ || Op == 6 /*OpMemberName*/)
      Keep = false;
    else if (Op == 71 || Op == 72 || Op == 332 || Op == 5632 || Op == 5633 ||
             Op == 39 /*OpTypeForwardPointer*/)
      Keep = Live[W[I + 1]];
    else if (!InFunctions && ResultAt(Op))
      Keep = Live[W[I + ResultAt(Op)]];
    if (Keep)
      Out.insert(Out.end(), W.begin() + I, W.begin() + I + N);
  }
  // NVIDIA's compiler segfaults when the id bound dwarfs the module, so pad it
  // with an OpSourceExtension, which goes before the names and annotations.
  if (Out.size() < Bound / 64) {
    size_t At = 5;
    for (; At < Out.size(); At += Out[At] >> 16) {
      uint32_t Op = Out[At] & 0xffff;
      if (Op != 17 && Op != 10 && Op != 11 && Op != 14 && Op != 15 &&
          Op != 16 && Op != 331)
        break;
    }
    size_t Words = std::min<size_t>(Bound / 64 - Out.size() + 2, 0xffff);
    std::vector<uint32_t> Pad(Words, 0x20202020);
    Pad[0] = uint32_t(Words) << 16 | 4;
    Pad.back() = 0;
    Out.insert(Out.begin() + At, Pad.begin(), Pad.end());
  }
  return Out;
}

void CHIPModuleVulkan::compile(chipstar::Device *ChipDev) {
  logTrace("CHIPModuleVulkan::compile()");
  std::lock_guard<std::mutex> Lock(ModuleMtx_);
  ChipDevice_ = static_cast<CHIPDeviceVulkan *>(ChipDev);
  if (ChipDevice_ == nullptr)
    CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::compile called with null device",
                          hipErrorInitializationError);

  VkDevice Dev = ChipDevice_->getLogicalDevice();
  if (Dev == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::compile: logical device not "
                          "initialized",
                          hipErrorInitializationError);

  auto SrcBin = Src_->getBinary();
  const size_t SizeBytes = SrcBin.size();
  if (SizeBytes == 0 || (SizeBytes % sizeof(uint32_t)) != 0)
    CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::compile: SPV binary size invalid",
                          hipErrorInvalidImage);

  createModulePipelineCache(SrcBin);
  // Rejected kernels are absent from FuncInfoMap, so only their own launches
  // fail, unless none but chipStar's own (__chip_*) kernels are left.
  if (!getInfo().BuildError.empty()) {
    const auto &Kernels = getInfo().FuncInfoMap;
    if (std::all_of(Kernels.begin(), Kernels.end(), [](const auto &Kv) {
          return Kv.first.rfind("__chip_", 0) == 0;
        }))
      CHIPERR_LOG_AND_THROW("Device compiler errors:\n" + getInfo().BuildError,
                            hipErrorSharedObjectInitFailed);
    logError("Device compiler errors:\n{}", getInfo().BuildError);
  }

  // A function without a body is a device symbol nobody defined; the SPIR-V
  // preprocessing already logged its name.
  {
    const auto *W = reinterpret_cast<const uint32_t *>(SrcBin.data());
    size_t N = SizeBytes / sizeof(uint32_t);
    bool InFn = false, HasBody = false;
    for (size_t I = 5; I < N;) {
      uint32_t Op = W[I] & 0xffff, Wc = W[I] >> 16;
      if (Wc == 0)
        break;
      if (Op == 54 /*OpFunction*/) {
        InFn = true;
        HasBody = false;
      } else if (Op == 248 /*OpLabel*/) {
        HasBody = true;
      } else if (Op == 56 /*OpFunctionEnd*/ && InFn) {
        if (!HasBody)
          CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::compile: module calls "
                                "undefined device functions",
                                hipErrorSharedObjectInitFailed);
        InFn = false;
      }
      I += Wc;
    }
  }

  // Some function of the module reads through addresses.
  bool PhysicalPointers = false;
  // One shader module for every entry point.
  {
    std::vector<uint32_t> Words(SizeBytes / sizeof(uint32_t));
    std::memcpy(Words.data(), SrcBin.data(), SizeBytes);
    DynSharedElemBytes_ = specializeDynamicShared(Words, StaticSharedBytes_,
                                                  DynElemBytes_,
                                                  PrivateBytes_, DynSpecId_);
    dropUnsupportedFloatModes(Words, ChipDevice_->getFloatControls());
    dropExportLinkage(Words);
    lowerUnsupportedAtomics(Words, *ChipDevice_, LockBinding_);
    for (size_t I = 5; I < Words.size() && (Words[I] >> 16);
         I += Words[I] >> 16)
      PhysicalPointers |= (Words[I] & 0xffff) == 120 /*OpConvertUToPtr*/;
    // WORKAROUND(CHIP-SPV/chipStar#1817, no public NVIDIA tracker): the NVIDIA
    // driver gets wrong results from calls to DontInline functions; the hint is
    // optional. Remove when NVIDIA drivers compute them correctly.
    for (size_t I = 5; ChipDevice_->getProperties().vendorID == 0x10de &&
                       I < Words.size() && (Words[I] >> 16);
         I += Words[I] >> 16)
      if ((Words[I] & 0xffff) == 54 /*OpFunction*/ && (Words[I] >> 16) >= 5)
        Words[I + 3] &= ~2u /*DontInline*/;
    translateHostAddresses(Words, ChipDevice_->getHostRangesAddress());
    addNoContraction(Words);
    decorateStorageBuffersCoherent(Words);
    makeVolatileAccessesCoherent(Words);
    if (ChipDevice_->hasDeviceClock())
      useDeviceClock(Words);
    VkShaderModuleCreateInfo Ci{};
    Ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    Ci.codeSize = Words.size() * sizeof(uint32_t);
    Ci.pCode = Words.data();
    VkResult R =
        vkCreateShaderModule(Dev, &Ci, /*pAlloc=*/nullptr, &ShaderModule_);
    if (Words.size() * sizeof(uint32_t) > (1u << 20))
      LargeModule_ = std::move(Words);
    if (R != VK_SUCCESS || ShaderModule_ == VK_NULL_HANDLE) {
      ShaderModule_ = VK_NULL_HANDLE;
      CHIPERR_LOG_AND_THROW(
          "CHIPModuleVulkan::compile: vkCreateShaderModule failed",
          hipErrorInitializationError);
    }
  }

  // Per-kernel argument bindings, from the reflection.
  const SPVModuleInfo &Info = getInfo();
  for (auto &Kv : Info.FuncInfoMap) {
    const std::string &Name = Kv.first;
    const SPVFuncInfo *FInfo = Kv.second.get();
    if (FInfo == nullptr)
      continue;

    VulkanKernelReflection Refl;
    Refl.Name = Name;
    uint32_t NextBinding = 0;
    uint32_t PCRunningOffset = 0;
    uint32_t MaxPCEnd = 0;
    // Position in Args_[]; device global arguments are hidden and take none.
    int32_t HipSrcIdx = 0;
    Refl.PodBufferBinding = FInfo->ArgsBinding;
    Refl.LockBinding = LockBinding_;
    Refl.PhysicalPointers = PhysicalPointers;
    if (FInfo->ArgsBinding >= 0)
      Refl.MaxDescriptorBinding = FInfo->ArgsBinding;
    FInfo->visitKernelArgs([&](const SPVFuncInfo::KernelArg &A) {
      const uint32_t Ord = static_cast<uint32_t>(A.Index);
      switch (A.Kind) {
      case SPVTypeKind::Pointer:
      case SPVTypeKind::DeviceGlobal: {
        if (A.DevGlobalName == ChipVulkanSliceArg) {
          Refl.SliceOffset = A.PushConstOffset;
          MaxPCEnd = std::max<uint32_t>(MaxPCEnd, A.PushConstOffset + A.Size);
          break;
        }
        VulkanStorageBufferArg Buf;
        Buf.Ordinal = Ord;
        Buf.Binding = A.Binding >= 0 ? static_cast<uint32_t>(A.Binding)
                                     : NextBinding;
        NextBinding = std::max(NextBinding, Buf.Binding + 1);
        if (A.Kind == SPVTypeKind::Pointer)
          Buf.HipSourceIndex = HipSrcIdx++;
        if (A.DevGlobalName.rfind(ChipVulkanLocalMemPrefix, 0) == 0) {
          Buf.LocalMem = true;
          Refl.LocalMemBytes = static_cast<uint32_t>(strtoul(
              A.DevGlobalName.c_str() + strlen(ChipVulkanLocalMemPrefix),
              nullptr, 10));
          Refl.LocalMemBinding = static_cast<int32_t>(Buf.Binding);
        } else if (A.DevGlobalName.rfind(ChipArgFieldPrefix, 0) == 0)
          sscanf(A.DevGlobalName.c_str() + strlen(ChipArgFieldPrefix), "%d_%u",
                 &Buf.FieldArg, &Buf.FieldOffset);
        else
          Buf.DevGlobalName = A.DevGlobalName;
        Buf.PCOffset = A.PushConstOffset;
        Buf.HasAddr = A.Size >= 16;
        if (A.PushConstOffset >= 0)
          MaxPCEnd = std::max<uint32_t>(MaxPCEnd, A.PushConstOffset +
                                                      (Buf.HasAddr ? 16 : 8));
        Refl.Buffers.push_back(Buf);
        if (Buf.Binding > Refl.MaxDescriptorBinding)
          Refl.MaxDescriptorBinding = Buf.Binding;
        break;
      }
      case SPVTypeKind::POD: {
        VulkanPushConstantArg Pc;
        Pc.Ordinal = Ord;
        Pc.Offset = A.PushConstOffset >= 0
                        ? static_cast<uint32_t>(A.PushConstOffset)
                        : PCRunningOffset;
        Pc.Size = static_cast<uint32_t>(A.Size);
        PCRunningOffset += Pc.Size;
        if (Pc.Offset + Pc.Size > MaxPCEnd)
          MaxPCEnd = Pc.Offset + Pc.Size;
        Pc.HipSourceIndex = HipSrcIdx++;
        Refl.PushConst.push_back(Pc);
        break;
      }
      case SPVTypeKind::Image:
      case SPVTypeKind::Sampler:
        CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::compile: image/sampler "
                              "kernel arg unsupported on Vulkan",
                              hipErrorNotSupported);
      case SPVTypeKind::PODByRef:
        CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::compile: PODByRef arg "
                              "(spilled) unsupported on Vulkan",
                              hipErrorNotSupported);
      default:
        break;
      }
    });
    // Vulkan requires push-constant ranges to be 4-byte aligned.
    Refl.PushConstantBlockSize = (MaxPCEnd + 3u) & ~3u;

    Reflection_.emplace(Name, std::move(Refl));
  }

  for (auto &Kv : Info.FuncInfoMap) {
    const std::string &HostFName = Kv.first;
    SPVFuncInfo *FuncInfo = findFunctionInfo(HostFName);
    if (FuncInfo == nullptr)
      continue;
    CHIPKernelVulkan *KernelPtr =
        new CHIPKernelVulkan(HostFName, FuncInfo, this);
    KernelPtr->bindReflection(getReflection(HostFName));
    addKernel(KernelPtr);
  }

  logTrace("CHIPModuleVulkan::compile: {} kernels, shader-module={}",
           Reflection_.size(),
           reinterpret_cast<void *>(ShaderModule_));
}

const VulkanKernelReflection *
CHIPModuleVulkan::getReflection(const std::string &Name) const {
  auto It = Reflection_.find(Name);
  return It == Reflection_.end() ? nullptr : &It->second;
}

namespace {

// Free functions, so callers holding ModuleMtx_ need not lock it again.
inline VkDescriptorSetLayout
buildDescriptorSetLayout(VkDevice Dev, const VulkanKernelReflection &Refl) {
  std::vector<VkDescriptorSetLayoutBinding> Bindings;
  Bindings.reserve(Refl.Buffers.size());
  for (const auto &B : Refl.Buffers) {
    VkDescriptorSetLayoutBinding LB{};
    LB.binding = B.Binding;
    LB.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    LB.descriptorCount = 1;
    LB.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    LB.pImmutableSamplers = nullptr;
    Bindings.push_back(LB);
  }
  if (Refl.PodBufferBinding >= 0) {
    VkDescriptorSetLayoutBinding LB{};
    LB.binding = static_cast<uint32_t>(Refl.PodBufferBinding);
    LB.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    LB.descriptorCount = 1;
    LB.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    Bindings.push_back(LB);
  }
  if (Refl.LockBinding >= 0)
    Bindings.push_back({static_cast<uint32_t>(Refl.LockBinding),
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                        VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  VkDescriptorSetLayoutCreateInfo Ci{};
  Ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  Ci.bindingCount = static_cast<uint32_t>(Bindings.size());
  Ci.pBindings = Bindings.empty() ? nullptr : Bindings.data();
  VkDescriptorSetLayout Layout = VK_NULL_HANDLE;
  VkResult R =
      vkCreateDescriptorSetLayout(Dev, &Ci, /*pAlloc=*/nullptr, &Layout);
  if (R != VK_SUCCESS || Layout == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("vkCreateDescriptorSetLayout failed",
                          hipErrorInitializationError);
  return Layout;
}

inline VkPipelineLayout buildPipelineLayout(VkDevice Dev,
                                            VkDescriptorSetLayout DSL,
                                            uint32_t PCSize) {
  VkPushConstantRange PCRange{};
  PCRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  PCRange.offset = 0;
  PCRange.size = PCSize;
  VkPipelineLayoutCreateInfo Ci{};
  Ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  Ci.setLayoutCount = 1;
  Ci.pSetLayouts = &DSL;
  Ci.pushConstantRangeCount = (PCSize > 0) ? 1u : 0u;
  Ci.pPushConstantRanges = (PCSize > 0) ? &PCRange : nullptr;
  VkPipelineLayout Layout = VK_NULL_HANDLE;
  VkResult R = vkCreatePipelineLayout(Dev, &Ci, /*pAlloc=*/nullptr, &Layout);
  if (R != VK_SUCCESS || Layout == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("vkCreatePipelineLayout failed",
                          hipErrorInitializationError);
  return Layout;
}

} // namespace

VkDescriptorSetLayout
CHIPModuleVulkan::getOrCreateDescriptorSetLayout(const std::string &KernelName) {
  std::lock_guard<std::mutex> Lock(ModuleMtx_);
  auto It = DSLayouts_.find(KernelName);
  if (It != DSLayouts_.end())
    return It->second;

  const VulkanKernelReflection *Refl = getReflection(KernelName);
  if (Refl == nullptr)
    CHIPERR_LOG_AND_THROW(
        "CHIPModuleVulkan::getOrCreateDescriptorSetLayout: no reflection",
        hipErrorInvalidImage);
  if (ChipDevice_ == nullptr)
    CHIPERR_LOG_AND_THROW(
        "CHIPModuleVulkan::getOrCreateDescriptorSetLayout: device unbound",
        hipErrorInitializationError);

  VkDescriptorSetLayout Layout =
      buildDescriptorSetLayout(ChipDevice_->getLogicalDevice(), *Refl);
  DSLayouts_[KernelName] = Layout;
  return Layout;
}

VkPipelineLayout
CHIPModuleVulkan::getOrCreatePipelineLayout(const std::string &KernelName) {
  VkDescriptorSetLayout DSL = getOrCreateDescriptorSetLayout(KernelName);
  std::lock_guard<std::mutex> Lock(ModuleMtx_);
  auto It = PipelineLayouts_.find(KernelName);
  if (It != PipelineLayouts_.end())
    return It->second;

  const VulkanKernelReflection *Refl = getReflection(KernelName);
  if (Refl == nullptr)
    CHIPERR_LOG_AND_THROW(
        "CHIPModuleVulkan::getOrCreatePipelineLayout: no reflection",
        hipErrorInvalidImage);
  if (ChipDevice_ == nullptr)
    CHIPERR_LOG_AND_THROW(
        "CHIPModuleVulkan::getOrCreatePipelineLayout: device unbound",
        hipErrorInitializationError);
  VkPipelineLayout Layout = buildPipelineLayout(
      ChipDevice_->getLogicalDevice(), DSL, Refl->pushConstantRangeSize());
  PipelineLayouts_[KernelName] = Layout;
  return Layout;
}

size_t
CHIPModuleVulkan::maxDynamicSharedBytes(const std::string &Kernel) const {
  size_t Limit = ChipDevice_
                     ? ChipDevice_->getAttr(
                           hipDeviceAttributeMaxSharedMemoryPerBlock)
                     : 0;
  size_t Static = getStaticSharedBytes(Kernel);
  auto It = DynElemBytes_.find(Kernel);
  size_t Elem = It == DynElemBytes_.end() ? 1 : It->second;
  size_t Free = Static > Limit ? 0 : (Limit - Static) / Elem * Elem;
  // Launches allocate at least the module's widest dynamic element.
  return It != DynElemBytes_.end() && Free < DynSharedElemBytes_ ? 0 : Free;
}

VkPipeline CHIPModuleVulkan::getOrCreatePipeline(const std::string &KernelName,
                                                  dim3 BlockDim,
                                                  size_t DynSharedBytes) {
  // Whole elements of this kernel's array, and at least the module's widest
  // element so that every dynamic array type keeps a nonzero length.
  auto Elem = DynElemBytes_.find(KernelName);
  size_t E = Elem == DynElemBytes_.end() ? 1 : Elem->second;
  size_t Max = maxDynamicSharedBytes(KernelName);
  size_t Shared = 0;
  if (Elem == DynElemBytes_.end())
    Shared = DynSharedElemBytes_; // Unused here: one pipeline per block size.
  else if (DynSharedBytes <= Max)
    Shared = std::max<size_t>((std::max<size_t>(DynSharedBytes, 1) + E - 1) /
                                  E * E,
                              DynSharedElemBytes_);
  if (DynSharedBytes > Max || (Elem != DynElemBytes_.end() && Shared > Max) ||
      getStaticSharedBytes(KernelName) >
          static_cast<size_t>(ChipDevice_->getAttr(
              hipDeviceAttributeMaxSharedMemoryPerBlock)))
    CHIPERR_LOG_AND_THROW("CHIPModuleVulkan::getOrCreatePipeline: shared "
                          "memory does not fit the device limit",
                          hipErrorInvalidValue);
  const std::string CacheKey = KernelName + ":" + std::to_string(BlockDim.x) +
                               "x" + std::to_string(BlockDim.y) + "x" +
                               std::to_string(BlockDim.z) + ":" +
                               std::to_string(Shared);
  VkPipelineLayout PLayout = getOrCreatePipelineLayout(KernelName);
  std::lock_guard<std::mutex> Lock(ModuleMtx_);
  auto It = Pipelines_.find(CacheKey);
  if (It != Pipelines_.end())
    return It->second;

  if (ChipDevice_ == nullptr || ShaderModule_ == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW(
        "CHIPModuleVulkan::getOrCreatePipeline: module not compiled",
        hipErrorInitializationError);
  VkDevice Dev = ChipDevice_->getLogicalDevice();

  // The compiler declares the workgroup size as LocalSizeId of
  // specialization constants 0, 1, 2; fill them with the block size.
  struct SpecData {
    uint32_t X, Y, Z, Shared;
  } Spec{BlockDim.x, BlockDim.y, BlockDim.z, static_cast<uint32_t>(Shared)};
  VkSpecializationMapEntry Entries[4] = {
      {0, offsetof(SpecData, X), sizeof(uint32_t)},
      {1, offsetof(SpecData, Y), sizeof(uint32_t)},
      {2, offsetof(SpecData, Z), sizeof(uint32_t)},
      {DynSpecId_, offsetof(SpecData, Shared), sizeof(uint32_t)},
  };
  VkSpecializationInfo SpecInfo{};
  SpecInfo.mapEntryCount = DynSharedElemBytes_ != 0 ? 4 : 3;
  SpecInfo.pMapEntries = Entries;
  SpecInfo.dataSize = sizeof(SpecData);
  SpecInfo.pData = &Spec;

  VkPipelineShaderStageCreateInfo Stage{};
  Stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  Stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  Stage.module = ShaderModule_;
  Stage.pName = KernelName.c_str();
  Stage.pSpecializationInfo = &SpecInfo;
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo SgReq{};
  SgReq.sType =
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
  SgReq.requiredSubgroupSize = ChipDevice_->getRequiredSubgroupSize();
  if (SgReq.requiredSubgroupSize)
    Stage.pNext = &SgReq;

  VkComputePipelineCreateInfo Ci{};
  Ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  Ci.stage = Stage;
  Ci.layout = PLayout;
  Ci.basePipelineHandle = VK_NULL_HANDLE;
  Ci.basePipelineIndex = -1;

  VkShaderModule Pruned = VK_NULL_HANDLE;
  if (!LargeModule_.empty()) {
    std::vector<uint32_t> Words = pruneToEntry(LargeModule_, KernelName);
    VkShaderModuleCreateInfo ModCi{};
    ModCi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ModCi.codeSize = Words.size() * sizeof(uint32_t);
    ModCi.pCode = Words.data();
    if (vkCreateShaderModule(Dev, &ModCi, nullptr, &Pruned) == VK_SUCCESS)
      Ci.stage.module = Pruned;
  }

  VkPipeline Pipeline = VK_NULL_HANDLE;
  VkResult R = vkCreateComputePipelines(
      Dev,
      PipelineCache_ != VK_NULL_HANDLE ? PipelineCache_
                                       : ChipDevice_->getPipelineCache(),
      /*createInfoCount=*/1, &Ci, /*pAlloc=*/nullptr, &Pipeline);
  if (Pruned != VK_NULL_HANDLE)
    vkDestroyShaderModule(Dev, Pruned, nullptr);
  if (R != VK_SUCCESS || Pipeline == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("vkCreateComputePipelines failed (VkResult=" +
                              std::to_string(static_cast<int>(R)) +
                              " kernel=" + KernelName + ")",
                          hipErrorInitializationError);
  Pipelines_[CacheKey] = Pipeline;
  storeModulePipelineCache();
  return Pipeline;
}

// ============================================================================
// CHIPKernelVulkan
// ============================================================================

CHIPKernelVulkan::CHIPKernelVulkan(std::string HostFName, SPVFuncInfo *FuncInfo,
                                   CHIPModuleVulkan *Parent)
    : chipstar::Kernel(std::move(HostFName), FuncInfo), Module_(Parent) {
}

CHIPKernelVulkan::~CHIPKernelVulkan() = default;

hipError_t CHIPKernelVulkan::getAttributes(hipFuncAttributes *Attr) {
  chipstar::Device *Dev = ::Backend->getActiveDevice();
  *Attr = hipFuncAttributes{};
  Attr->binaryVersion = 10;
  Attr->ptxVersion = 10;
  Attr->maxThreadsPerBlock = Dev->getAttr(hipDeviceAttributeMaxThreadsPerBlock);
  Attr->sharedSizeBytes = Module_->getStaticSharedBytes(getName());
  Attr->localSizeBytes = Module_->getPrivateBytes(getName());
  Attr->maxDynamicSharedSizeBytes = static_cast<int>(
      Module_->maxDynamicSharedBytes(getName()));
  return hipSuccess;
}

chipstar::Module *CHIPKernelVulkan::getModule() { return Module_; }

const chipstar::Module *CHIPKernelVulkan::getModule() const { return Module_; }

// ============================================================================
// CHIPExecItemVulkan
// ============================================================================

CHIPExecItemVulkan::CHIPExecItemVulkan(dim3 GridDim, dim3 BlockDim,
                                       size_t SharedMem, hipStream_t ChipQueue)
    : chipstar::ExecItem(GridDim, BlockDim, SharedMem, ChipQueue) {}

CHIPExecItemVulkan::CHIPExecItemVulkan(const CHIPExecItemVulkan &Other)
    : CHIPExecItemVulkan(Other.GridDim_, Other.BlockDim_, Other.SharedMem_,
                         Other.ChipQueue_) {
  ChipKernel_ = Other.ChipKernel_;
  this->ArgsSetup = false;
  this->Args_ = Other.Args_;
}

CHIPExecItemVulkan::~CHIPExecItemVulkan() = default;

chipstar::ExecItem *CHIPExecItemVulkan::clone() const {
  return new CHIPExecItemVulkan(*this);
}

void CHIPExecItemVulkan::setKernel(chipstar::Kernel *Kernel) {
  assert(Kernel && "Kernel is nullptr!");
  ChipKernel_ = static_cast<CHIPKernelVulkan *>(Kernel);
  this->ArgsSetup = false;
  const auto *Refl = ChipKernel_->getReflection();
  if (Refl != nullptr) {
    PushConstantBlob_.assign(Refl->PushConstantBlockSize, 0);
    BufferBindings_.assign(Refl->MaxDescriptorBinding + 1, VK_NULL_HANDLE);
    BufferRanges_.assign(Refl->MaxDescriptorBinding + 1, VK_WHOLE_SIZE);
  }
}

chipstar::Kernel *CHIPExecItemVulkan::getKernel() { return ChipKernel_; }

void CHIPExecItemVulkan::setupAllArgs() {
  assert(ChipKernel_ && "setupAllArgs called before setKernel");
  const auto *Refl = ChipKernel_->getReflection();
  if (Refl == nullptr)
    CHIPERR_LOG_AND_THROW("ExecItem::setupAllArgs: kernel has no reflection",
                          hipErrorLaunchFailure);
  auto *Mod = static_cast<CHIPModuleVulkan *>(ChipKernel_->getModule());
  auto *Dev = Mod->getDevice();
  auto *Ctx = Dev->getContext();

  struct PointerField {
    int32_t PCOffset;
    uint64_t Offset;
    uint64_t Addr;
    bool HasAddr;
  };
  std::vector<PointerField> PointerOffsets;
  for (const auto &Buf : Refl->Buffers) {
    if (Buf.LocalMem) {
      // The queue binds the buffer at launch; the kernel indexes from its start.
      PointerOffsets.push_back({Buf.PCOffset, 0, 0, false});
      continue;
    }
    int32_t ArgsIdx =
        Buf.HipSourceIndex >= 0 ? Buf.HipSourceIndex : (int32_t)Buf.Ordinal;
    void *HipPtr;
    if (Buf.FieldArg >= 0) {
      std::memcpy(&HipPtr,
                  static_cast<char *>(Args_[Buf.FieldArg]) + Buf.FieldOffset,
                  sizeof(HipPtr));
    } else if (Buf.DevGlobalName.empty()) {
      HipPtr = *reinterpret_cast<void **>(Args_[ArgsIdx]);
    } else {
      SPVFuncInfo::KernelArg DG{};
      DG.DevGlobalName = Buf.DevGlobalName;
      HipPtr = chipstar::getDeviceGlobalArgAddr(ChipKernel_, DG);
    }
    size_t Offset = 0;
    void *ClientPtr = HipPtr;
    // A null pointer argument is legal as long as the kernel never
    // dereferences it; bind a small placeholder buffer.
    bool IsNull = HipPtr == nullptr;
    if (IsNull)
      HipPtr = Ctx->getNullArgPlaceholder();
    const auto *Entry = Ctx->getDevPtrEntryContaining(HipPtr, Offset);
    // One past the end of an allocation is a valid pointer to step back from.
    if (Entry == nullptr) {
      Entry = Ctx->getDevPtrEntryContaining(
          static_cast<const char *>(HipPtr) - 1, Offset);
      Offset += Entry != nullptr;
    }
    // Pointers chipStar did not allocate (plain host memory) are not
    // accessible from the device; bind the placeholder, so a kernel that only
    // passes the pointer along (e.g. to a stateless functor) still runs.
    if (Entry == nullptr) {
      logWarn("kernel pointer argument {} is not a device allocation; the "
              "kernel must not dereference it",
              HipPtr);
      Offset = 0;
      Entry = Ctx->getDevPtrEntryContaining(Ctx->getNullArgPlaceholder(),
                                            Offset);
    }
    if (Entry == nullptr) {
      std::string Msg = "ExecItem::setupAllArgs: unregistered device pointer "
                        "for kernel arg at ordinal " +
                        std::to_string(Buf.Ordinal);
      CHIPERR_LOG_AND_THROW(Msg, hipErrorInvalidDevicePointer);
    }
    // Bind the whole allocation; the kernel adds the pointer's offset.
    BufferBindings_[Buf.Binding] = Entry->Buffer;
    // Whole words: an 8 or 16 bit atomic accesses the word around it.
    BufferRanges_[Buf.Binding] = (Entry->Size + 3) / 4 * 4;
    // The kernel compares pointers with null by this offset.
    PointerOffsets.push_back(
        {Buf.PCOffset, IsNull ? 1ull << 63 : static_cast<uint64_t>(Offset),
         reinterpret_cast<uint64_t>(ClientPtr), Buf.HasAddr});
  }
  for (const auto &Pc : Refl->PushConst) {
    int32_t ArgsIdx =
        Pc.HipSourceIndex >= 0 ? Pc.HipSourceIndex : (int32_t)Pc.Ordinal;
    std::memcpy(PushConstantBlob_.data() + Pc.Offset, Args_[ArgsIdx], Pc.Size);
  }
  for (const auto &[PCOffset, Offset, Addr, HasAddr] : PointerOffsets) {
    if (PCOffset < 0 || PCOffset + sizeof(Offset) > PushConstantBlob_.size())
      continue;
    std::memcpy(PushConstantBlob_.data() + PCOffset, &Offset, sizeof(Offset));
    // The pointer's value as the client sees it; 0 for null.
    if (HasAddr && PCOffset + 16 <= PushConstantBlob_.size())
      std::memcpy(PushConstantBlob_.data() + PCOffset + 8, &Addr, sizeof(Addr));
  }
  this->ArgsSetup = true;
}

// ============================================================================
// CHIPContextVulkan
// ============================================================================

CHIPContextVulkan::CHIPContextVulkan() = default;

CHIPContextVulkan::~CHIPContextVulkan() = default;

void *CHIPContextVulkan::allocateImpl(size_t Size, size_t Alignment,
                                      hipMemoryType MemType,
                                      chipstar::HostAllocFlags Flags) {
  LOCK(ContextMtx); // CHIPContextVulkan::DevPtrToEntry_

  CHIPDeviceVulkan *Dev = getVulkanDevice();
  if (!Dev)
    CHIPERR_LOG_AND_THROW("CHIPContextVulkan::allocateImpl: no device bound "
                          "to context",
                          hipErrorInvalidContext);
  VmaAllocator Allocator = Dev->getAllocator();
  if (Allocator == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("CHIPContextVulkan::allocateImpl: VMA allocator is "
                          "not initialized",
                          hipErrorInvalidContext);

  VkBufferCreateInfo BufInfo{};
  BufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  // A spare byte keeps one allocation's end from being the next one's start.
  BufInfo.size = (Size + 4) / 4 * 4; // And binds its last word whole.
  BufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  BufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo AllocInfo{};
  // HIP guarantees 256-byte aligned device allocations.
  AllocInfo.minAlignment =
      std::max<VkDeviceSize>(static_cast<VkDeviceSize>(Alignment), 256);
  AllocInfo.pUserData = nullptr;

  // Host memory is HOST_VISIBLE | HOST_COHERENT whatever the flags.
  (void)Flags;

  // A device allocation's HIP pointer is its buffer device address, so
  // [pointer, pointer + size) ranges never overlap; a host-visible one's is
  // its mapped host address.
  void *RetPtr = nullptr;
  VkBuffer Buffer = VK_NULL_HANDLE;
  VmaAllocation Allocation = VK_NULL_HANDLE;
  VmaAllocationInfo AllocResult{};
  VkResult Status = VK_ERROR_UNKNOWN;

  switch (MemType) {
  case hipMemoryTypeDevice: {
    AllocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    AllocInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    Status = vmaCreateBuffer(Allocator, &BufInfo, &AllocInfo, &Buffer,
                             &Allocation, &AllocResult);
    if (Status != VK_SUCCESS || Allocation == VK_NULL_HANDLE)
      CHIPERR_LOG_AND_THROW("vmaCreateBuffer (device) failed",
                            hipErrorOutOfMemory);
    VkBufferDeviceAddressInfo Bdai{};
    Bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    Bdai.buffer = Buffer;
    RetPtr = reinterpret_cast<void *>(
        vkGetBufferDeviceAddress(Dev->getLogicalDevice(), &Bdai));
    break;
  }
  case hipMemoryTypeHost: {
    // System memory, not the device-local BAR that CPU_TO_GPU picks on a
    // ReBAR GPU: host reads from BAR are uncached and very slow.
    AllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    AllocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    AllocInfo.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    AllocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    Status = vmaCreateBuffer(Allocator, &BufInfo, &AllocInfo, &Buffer,
                             &Allocation, &AllocResult);
    if (Status != VK_SUCCESS || Allocation == VK_NULL_HANDLE ||
        AllocResult.pMappedData == nullptr)
      CHIPERR_LOG_AND_THROW("vmaCreateBuffer (host) failed",
                            hipErrorOutOfMemory);
    RetPtr = AllocResult.pMappedData;
    break;
  }
  case hipMemoryTypeManaged:
  case hipMemoryTypeUnified: {
    // Cached system memory as for hipMemoryTypeHost: host loops over uncached
    // ReBAR VRAM are too slow.
    AllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    AllocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    AllocInfo.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    AllocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    Status = vmaCreateBuffer(Allocator, &BufInfo, &AllocInfo, &Buffer,
                             &Allocation, &AllocResult);
    if (Status != VK_SUCCESS || Allocation == VK_NULL_HANDLE ||
        AllocResult.pMappedData == nullptr) {
      AllocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
      AllocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      AllocInfo.preferredFlags = 0;
      AllocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
      Status = vmaCreateBuffer(Allocator, &BufInfo, &AllocInfo, &Buffer,
                               &Allocation, &AllocResult);
      if (Status != VK_SUCCESS || Allocation == VK_NULL_HANDLE ||
          AllocResult.pMappedData == nullptr)
        CHIPERR_LOG_AND_THROW("vmaCreateBuffer (managed) failed",
                              hipErrorOutOfMemory);
    }
    RetPtr = AllocResult.pMappedData;
    break;
  }
  default:
    CHIPERR_LOG_AND_THROW(
        "CHIPContextVulkan::allocateImpl: unsupported hipMemoryType",
        hipErrorInvalidValue);
  }

  DevPtrEntry Entry;
  Entry.Buffer = Buffer;
  Entry.Allocation = Allocation;
  Entry.AllocInfo = AllocResult;
  Entry.Size = Size;
  Entry.MemType = MemType;
  Entry.Flags = Flags;
  DevPtrToEntry_.emplace(static_cast<const void *>(RetPtr), Entry);
  if (MemType != hipMemoryTypeDevice)
    Dev->addHostRange(RetPtr, Size, Buffer);
  return RetPtr;
}

bool CHIPContextVulkan::isAllocatedPtrMappedToVM(void *Ptr) {
  LOCK(ContextMtx); // CHIPContextVulkan::DevPtrToEntry_
  return DevPtrToEntry_.find(Ptr) != DevPtrToEntry_.end();
}

void CHIPContextVulkan::freeAll(VmaAllocator Allocator) {
  LOCK(ContextMtx); // CHIPContextVulkan::DevPtrToEntry_
  for (auto &[Ptr, Entry] : DevPtrToEntry_)
    vmaDestroyBuffer(Allocator, Entry.Buffer, Entry.Allocation);
  DevPtrToEntry_.clear();
}

void CHIPContextVulkan::freeImpl(void *Ptr) {
  if (!Ptr)
    return;

  LOCK(ContextMtx); // CHIPContextVulkan::DevPtrToEntry_

  auto It = DevPtrToEntry_.find(Ptr);
  if (It == DevPtrToEntry_.end()) {
    logError("CHIPContextVulkan::freeImpl: pointer {} not tracked by this "
             "context", Ptr);
    return;
  }

  CHIPDeviceVulkan *Dev = getVulkanDevice();
  VmaAllocator Allocator = Dev ? Dev->getAllocator() : VK_NULL_HANDLE;
  if (Dev && It->second.MemType != hipMemoryTypeDevice)
    Dev->removeHostRange(Ptr);
  if (Allocator != VK_NULL_HANDLE)
    vmaDestroyBuffer(Allocator, It->second.Buffer, It->second.Allocation);
  DevPtrToEntry_.erase(It);
}

const CHIPContextVulkan::DevPtrEntry *
CHIPContextVulkan::getDevPtrEntry(const void *DevPtr) const {
  auto It = DevPtrToEntry_.find(DevPtr);
  return It == DevPtrToEntry_.end() ? nullptr : &It->second;
}

const CHIPContextVulkan::DevPtrEntry *
CHIPContextVulkan::getDevPtrEntryContaining(const void *DevPtr,
                                            size_t &OutOffset) const {
  OutOffset = 0;
  if (!DevPtr)
    return nullptr;
  auto It = DevPtrToEntry_.find(DevPtr);
  if (It != DevPtrToEntry_.end()) {
    OutOffset = 0;
    return &It->second;
  }
  // Otherwise the entry with the greatest base below DevPtr, if it covers it.
  auto Ub = DevPtrToEntry_.upper_bound(DevPtr);
  if (Ub != DevPtrToEntry_.begin()) {
    --Ub;
    const auto *Bytes = static_cast<const uint8_t *>(DevPtr);
    const auto *BaseBytes = static_cast<const uint8_t *>(Ub->first);
    if (Bytes < BaseBytes + Ub->second.Size) {
      OutOffset = static_cast<size_t>(Bytes - BaseBytes);
      return &Ub->second;
    }
  }
  return nullptr;
}

void *CHIPContextVulkan::getPodArgBuffer() {
  std::call_once(PodArgOnce_, [this]() {
    PodArgBuffer_ = allocateImpl(PodArgBufferSize, 256, hipMemoryTypeDevice);
  });
  return PodArgBuffer_;
}

VkBuffer CHIPContextVulkan::getAtomicLockBuffer() {
  std::call_once(AtomicLockOnce_, [this]() {
    VkBufferCreateInfo BufInfo{};
    BufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    BufInfo.size = 16;
    BufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    // Device memory the host can zero: a discrete GPU contends several times
    // slower for a lock in system memory.
    VmaAllocationCreateInfo AllocInfo{};
    AllocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    AllocInfo.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    AllocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocator Allocator = getVulkanDevice()->getAllocator();
    DevPtrEntry Entry;
    checkVk(vmaCreateBuffer(Allocator, &BufInfo, &AllocInfo, &Entry.Buffer,
                            &Entry.Allocation, &Entry.AllocInfo),
            "vmaCreateBuffer (atomic lock) failed", hipErrorOutOfMemory);
    std::memset(Entry.AllocInfo.pMappedData, 0, BufInfo.size);
    vmaFlushAllocation(Allocator, Entry.Allocation, 0, VK_WHOLE_SIZE);
    AtomicLock_ = Entry.Buffer;
    LOCK(ContextMtx); // CHIPContextVulkan::DevPtrToEntry_
    DevPtrToEntry_.emplace(Entry.AllocInfo.pMappedData, Entry);
  });
  return AtomicLock_;
}

void *CHIPContextVulkan::getNullArgPlaceholder() {
  std::call_once(NullArgOnce_, [this]() {
    NullArgPlaceholder_ = allocateImpl(256, 256, hipMemoryTypeDevice);
  });
  return NullArgPlaceholder_;
}

CHIPDeviceVulkan *CHIPContextVulkan::getVulkanDevice() const {
  return static_cast<CHIPDeviceVulkan *>(ChipDevice_);
}

// ============================================================================
// CHIPDeviceVulkan
// ============================================================================

CHIPDeviceVulkan::CHIPDeviceVulkan(CHIPContextVulkan *ChipContext,
                                   VkPhysicalDevice PhysDev, int Idx)
    : chipstar::Device(ChipContext, Idx), PhysicalDevice_(PhysDev) {}

namespace {
inline void i8DrainCompletedStagings(VkDevice Dev);
} // namespace

CHIPDeviceVulkan::~CHIPDeviceVulkan() {
  // create() can fail partway, and the query pool is optional.
  if (LogicalDevice_ != VK_NULL_HANDLE) {
    VkResult Idle = vkDeviceWaitIdle(LogicalDevice_);
    // Buffers still alive at exit, which VMA requires freed first.
    if (Allocator_ != VK_NULL_HANDLE) {
      // Idle or lost, the device no longer uses them; a lost device's fence
      // may not say so.
      bool NotInUse = Idle == VK_SUCCESS || Idle == VK_ERROR_DEVICE_LOST;
      i8DrainCompletedStagings(NotInUse ? VK_NULL_HANDLE : LogicalDevice_);
      static_cast<CHIPContextVulkan *>(getContext())->freeAll(Allocator_);
    }

    {
      std::lock_guard<std::mutex> Lock(FencePoolMtx_);
      for (VkFence F : FencePool_)
        vkDestroyFence(LogicalDevice_, F, nullptr);
      FencePool_.clear();
    }
    if (TimestampQueryPool_ != VK_NULL_HANDLE) {
      vkDestroyQueryPool(LogicalDevice_, TimestampQueryPool_, nullptr);
      TimestampQueryPool_ = VK_NULL_HANDLE;
    }
    if (PipelineCache_ != VK_NULL_HANDLE) {
      vkDestroyPipelineCache(LogicalDevice_, PipelineCache_, nullptr);
      PipelineCache_ = VK_NULL_HANDLE;
    }
    RetiredHostRangeTables_.insert(RetiredHostRangeTables_.end(),
                                   {HostRangeRoot_, HostRangeTable_});
    for (MappedBuffer &B : RetiredHostRangeTables_)
      if (B.Buffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(Allocator_, B.Buffer, B.Allocation);
    if (Allocator_ != VK_NULL_HANDLE) {
      vmaDestroyAllocator(Allocator_);
      Allocator_ = VK_NULL_HANDLE;
    }
    vkDestroyDevice(LogicalDevice_, nullptr);
    LogicalDevice_ = VK_NULL_HANDLE;
  }
}
CHIPDeviceVulkan *CHIPDeviceVulkan::create(CHIPContextVulkan *ChipContext,
                                           VkPhysicalDevice PhysDev, int Idx) {
  CHIPDeviceVulkan *Dev = new CHIPDeviceVulkan(ChipContext, PhysDev, Idx);
  // Device::init() may allocate through the context.
  ChipContext->setDevice(Dev);
  // The destructor frees whatever handles were created.
  auto Fail = [&](const std::string &Msg) {
    ChipContext->setDevice(nullptr);
    delete Dev;
    CHIPERR_LOG_AND_THROW(Msg, hipErrorInitializationError);
  };

  Dev->Properties_ = {};
  vkGetPhysicalDeviceProperties(PhysDev, &Dev->Properties_);
  Dev->Features_ = {};
  vkGetPhysicalDeviceFeatures(PhysDev, &Dev->Features_);
  Dev->SubgroupProperties_ = {};
  Dev->SubgroupProperties_.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  Dev->FloatControls_ = {};
  Dev->FloatControls_.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
  Dev->SubgroupProperties_.pNext = &Dev->FloatControls_;
  VkPhysicalDeviceIDProperties IDProps{};
  IDProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
  Dev->FloatControls_.pNext = &IDProps;
  VkPhysicalDeviceProperties2 Props2{};
  Props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  Props2.pNext = &Dev->SubgroupProperties_;
  VkPhysicalDeviceSubgroupSizeControlProperties SizeCtlProps{};
  SizeCtlProps.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
  SizeCtlProps.pNext = Props2.pNext;
  Props2.pNext = &SizeCtlProps;
  vkGetPhysicalDeviceProperties2(PhysDev, &Props2);
  Dev->SubgroupProperties_.pNext = nullptr;
  Dev->FloatControls_.pNext = nullptr;
  std::memcpy(Dev->IpcUUID_, IDProps.deviceUUID, VK_UUID_SIZE);
  std::memcpy(Dev->IpcUUID_ + VK_UUID_SIZE, IDProps.driverUUID, VK_UUID_SIZE);

  VkPhysicalDeviceShaderFloat16Int8Features F16I8Features{};
  F16I8Features.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  // Features kernels may need: 16-bit storage (1.1), float atomics.
  VkPhysicalDeviceShaderClockFeaturesKHR Clock{};
  Clock.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
  VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT AtomicFloat2{};
  AtomicFloat2.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
  AtomicFloat2.pNext = &Clock;
  VkPhysicalDeviceSubgroupSizeControlFeatures SizeCtl{};
  SizeCtl.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
  Clock.pNext = &SizeCtl;
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT AtomicFloat{};
  AtomicFloat.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
  AtomicFloat.pNext = &AtomicFloat2;
  VkPhysicalDeviceVulkan11Features V11Features{};
  V11Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  V11Features.pNext = &AtomicFloat;
  F16I8Features.pNext = &V11Features;
  VkPhysicalDeviceVulkan12Features V12Features{};
  V12Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  V12Features.pNext = &F16I8Features;
  VkPhysicalDeviceFeatures2 Feat2{};
  Feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  Feat2.pNext = &V12Features;
  vkGetPhysicalDeviceFeatures2(PhysDev, &Feat2);

  Dev->HasShaderInt8_ = (V12Features.shaderInt8 == VK_TRUE) ||
                        (F16I8Features.shaderInt8 == VK_TRUE);
  Dev->HasShaderInt64_ = Feat2.features.shaderInt64 == VK_TRUE;

  uint32_t QFamCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(PhysDev, &QFamCount, nullptr);
  std::vector<VkQueueFamilyProperties> QFamProps(QFamCount);
  vkGetPhysicalDeviceQueueFamilyProperties(PhysDev, &QFamCount,
                                           QFamProps.data());
  uint32_t QFamIdx = ~0u;
  // Prefer the universal (graphics+compute) family: on Mesa ANV the
  // compute-only family on Xe2 (Arc B570) leaves dispatch writes invisible
  // to the following transfer. Fall back to any COMPUTE family.
  for (uint32_t i = 0; i < QFamCount; ++i) {
    if ((QFamProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
        (QFamProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
      QFamIdx = i;
      break;
    }
  }
  if (QFamIdx == ~0u) {
    for (uint32_t i = 0; i < QFamCount; ++i) {
      if (QFamProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        QFamIdx = i;
        break;
      }
    }
  }
  if (QFamIdx == ~0u) {
    Fail(std::string("No compute-capable queue family on Vulkan device: ") +
         Dev->Properties_.deviceName);
  }
  Dev->ComputeQueueFamilyIndex_ = QFamIdx;

  // Kernels require VK_KHR_shader_non_semantic_info.
  uint32_t ExtCount = 0;
  vkEnumerateDeviceExtensionProperties(PhysDev, nullptr, &ExtCount, nullptr);
  std::vector<VkExtensionProperties> AvailExts(ExtCount);
  vkEnumerateDeviceExtensionProperties(PhysDev, nullptr, &ExtCount,
                                       AvailExts.data());
  if (!vkPropertyListContains(AvailExts, &VkExtensionProperties::extensionName,
                              VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME)) {
    Fail(std::string("Vulkan device lacks VK_KHR_shader_non_semantic_info: ") +
         Dev->Properties_.deviceName);
  }

  const float QueuePriority = 1.0f;
  VkDeviceQueueCreateInfo QInfo{};
  QInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  QInfo.queueFamilyIndex = QFamIdx;
  QInfo.queueCount = 1;
  QInfo.pQueuePriorities = &QueuePriority;

  // Core 1.2 features still have to be enabled explicitly.
  VkPhysicalDeviceVulkan12Features Enable12{};
  Enable12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  Enable12.shaderInt8 = Dev->HasShaderInt8_ ? VK_TRUE : VK_FALSE;
  Enable12.hostQueryReset = VK_TRUE;
  Enable12.timelineSemaphore = VK_TRUE;
  Enable12.bufferDeviceAddress = VK_TRUE;
  Enable12.bufferDeviceAddressCaptureReplay = VK_FALSE;
  Enable12.storageBuffer8BitAccess = V12Features.storageBuffer8BitAccess;
  Enable12.uniformAndStorageBuffer8BitAccess =
      V12Features.uniformAndStorageBuffer8BitAccess;
  Enable12.storagePushConstant8 = V12Features.storagePushConstant8;
  Enable12.shaderFloat16 = V12Features.shaderFloat16;
  Enable12.shaderBufferInt64Atomics = V12Features.shaderBufferInt64Atomics;
  Enable12.shaderSharedInt64Atomics = V12Features.shaderSharedInt64Atomics;
  Enable12.shaderSubgroupExtendedTypes = V12Features.shaderSubgroupExtendedTypes;

  // Kernels take their workgroup size through LocalSizeId, which needs
  // maintenance4 (VUID-RuntimeSpirv-LocalSizeId-06434).
  VkPhysicalDeviceMaintenance4Features EnableM4{};
  EnableM4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
  EnableM4.maintenance4 = VK_TRUE;
  // Every supported 1.1 feature, and the float atomics the device has.
  V11Features.pNext = nullptr;
  EnableM4.pNext = &V11Features;

  Enable12.pNext = &EnableM4;

  VkPhysicalDeviceFeatures2 EnableFeat{};
  EnableFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  EnableFeat.pNext = &Enable12;
  EnableFeat.features.shaderInt64 = Dev->HasShaderInt64_ ? VK_TRUE : VK_FALSE;
  EnableFeat.features.shaderInt16 = Feat2.features.shaderInt16;
  EnableFeat.features.shaderFloat64 = Feat2.features.shaderFloat64;

  std::vector<const char *> DevExts = {
      VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME,
  };
  auto HasExt = [&](const char *Name) {
    return vkPropertyListContains(AvailExts,
                                  &VkExtensionProperties::extensionName, Name);
  };
  void **Tail = &V11Features.pNext;
  Dev->BufferInt64Atomics_ = V12Features.shaderBufferInt64Atomics == VK_TRUE;
  Dev->SharedInt64Atomics_ = V12Features.shaderSharedInt64Atomics == VK_TRUE;
  Dev->SubgroupExtendedTypes_ = V12Features.shaderSubgroupExtendedTypes == VK_TRUE;
  if (HasExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
    Dev->BufferFAdd32_ = AtomicFloat.shaderBufferFloat32AtomicAdd == VK_TRUE;
    Dev->BufferFAdd64_ = AtomicFloat.shaderBufferFloat64AtomicAdd == VK_TRUE;
    DevExts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    AtomicFloat.pNext = nullptr;
    *Tail = &AtomicFloat;
    Tail = &AtomicFloat.pNext;
  }
  if (HasExt(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME)) {
    DevExts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
    AtomicFloat2.pNext = nullptr;
    *Tail = &AtomicFloat2;
    Tail = &AtomicFloat2.pNext;
  }
  // IPC events: timeline semaphores shared as opaque fds.
  {
    VkSemaphoreTypeCreateInfo TypeInfo{};
    TypeInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    TypeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkPhysicalDeviceExternalSemaphoreInfo ExtInfo{};
    ExtInfo.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
    ExtInfo.pNext = &TypeInfo;
    ExtInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkExternalSemaphoreProperties ExtProps{};
    ExtProps.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
    vkGetPhysicalDeviceExternalSemaphoreProperties(PhysDev, &ExtInfo,
                                                   &ExtProps);
    const VkExternalSemaphoreFeatureFlags Need =
        VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT |
        VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
    Dev->HasIpcSemaphore_ =
        HasExt(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) &&
        (ExtProps.externalSemaphoreFeatures & Need) == Need;
    if (Dev->HasIpcSemaphore_)
      DevExts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
  }
  // SPIR-V 1.6 lets the driver pick any subgroup size in [min, max]; warp
  // intrinsics need it to be warpSize (the reported subgroupSize).
  // Prefer 32, HIP's warpSize on RDNA as on NVIDIA and Intel.
  uint32_t SgSize = Dev->SubgroupProperties_.subgroupSize;
  if (SizeCtlProps.minSubgroupSize <= 32 && SizeCtlProps.maxSubgroupSize >= 32)
    SgSize = 32;
  if (SizeCtl.subgroupSizeControl &&
      (SizeCtlProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
      SgSize * SizeCtlProps.maxComputeWorkgroupSubgroups >=
          Dev->Properties_.limits.maxComputeWorkGroupInvocations) {
    Dev->RequiredSubgroupSize_ = SgSize;
    Dev->SubgroupProperties_.subgroupSize = SgSize; // Reported as warpSize.
    SizeCtl.pNext = nullptr;
    SizeCtl.computeFullSubgroups = VK_FALSE;
    *Tail = &SizeCtl;
    Tail = &SizeCtl.pNext;
  }
  // For __builtin_readcyclecounter, which reads the device clock if it can.
  if (HasExt(VK_KHR_SHADER_CLOCK_EXTENSION_NAME) && Clock.shaderSubgroupClock) {
    DevExts.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    Clock.pNext = nullptr;
    Dev->DeviceClock_ = Clock.shaderDeviceClock == VK_TRUE;
    *Tail = &Clock;
  }

  VkDeviceCreateInfo DevInfo{};
  DevInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  DevInfo.pNext = &EnableFeat;
  DevInfo.queueCreateInfoCount = 1;
  DevInfo.pQueueCreateInfos = &QInfo;
  DevInfo.enabledExtensionCount = static_cast<uint32_t>(DevExts.size());
  DevInfo.ppEnabledExtensionNames = DevExts.data();

  VkResult R =
      vkCreateDevice(PhysDev, &DevInfo, nullptr, &Dev->LogicalDevice_);
  if (R != VK_SUCCESS) {
    Fail(std::string("vkCreateDevice failed: ") +
         std::to_string(static_cast<int>(R)));
  }

  vkGetDeviceQueue(Dev->LogicalDevice_, QFamIdx, 0, &Dev->ComputeQueue_);

  if (Dev->HasIpcSemaphore_) {
    Dev->GetSemaphoreFd_ = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(Dev->LogicalDevice_, "vkGetSemaphoreFdKHR"));
    Dev->ImportSemaphoreFd_ = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
        vkGetDeviceProcAddr(Dev->LogicalDevice_, "vkImportSemaphoreFdKHR"));
    Dev->HasIpcSemaphore_ = Dev->GetSemaphoreFd_ && Dev->ImportSemaphoreFd_;
  }

  VmaAllocatorCreateInfo AInfo{};
  AInfo.physicalDevice = PhysDev;
  AInfo.device = Dev->LogicalDevice_;
  AInfo.instance = static_cast<CHIPBackendVulkan *>(::Backend)->getInstance();
  AInfo.vulkanApiVersion = VK_API_VERSION_1_3;
  AInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  R = vmaCreateAllocator(&AInfo, &Dev->Allocator_);
  if (R != VK_SUCCESS) {
    Fail(std::string("vmaCreateAllocator failed: ") +
         std::to_string(static_cast<int>(R)));
  }
  Dev->HostRangeRoot_ = Dev->createMappedBuffer(1);

  VkPipelineCacheCreateInfo PCInfo{};
  PCInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  R = vkCreatePipelineCache(Dev->LogicalDevice_, &PCInfo, nullptr,
                            &Dev->PipelineCache_);
  if (R != VK_SUCCESS) {
    Fail(std::string("vkCreatePipelineCache failed: ") +
         std::to_string(static_cast<int>(R)));
  }

  Dev->TimestampValidBits_ = QFamProps[QFamIdx].timestampValidBits;
  if (Dev->Properties_.limits.timestampPeriod > 0.0f &&
      (Dev->Properties_.limits.timestampComputeAndGraphics ||
       QFamProps[QFamIdx].timestampValidBits > 0)) {
    VkQueryPoolCreateInfo QPInfo{};
    QPInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    QPInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    QPInfo.queryCount = CHIPDeviceVulkan::TimestampPoolSize_;
    R = vkCreateQueryPool(Dev->LogicalDevice_, &QPInfo, nullptr,
                          &Dev->TimestampQueryPool_);
    if (R != VK_SUCCESS) {
      Fail(std::string("vkCreateQueryPool failed: ") +
           std::to_string(static_cast<int>(R)));
    }
    Dev->TimestampFreeList_.reserve(CHIPDeviceVulkan::TimestampPoolSize_);
    for (int32_t i =
             static_cast<int32_t>(CHIPDeviceVulkan::TimestampPoolSize_) - 1;
         i >= 0; --i) {
      Dev->TimestampFreeList_.push_back(i);
    }
    // Needs the hostQueryReset feature.
    vkResetQueryPool(Dev->LogicalDevice_, Dev->TimestampQueryPool_, 0,
                     CHIPDeviceVulkan::TimestampPoolSize_);
  } else {
    logWarn("Vulkan device '{}' does not support timestamp queries; HIP event "
            "timing will fall back to host clock.",
            Dev->Properties_.deviceName);
  }

  Dev->init();
  return Dev;
}

chipstar::Context *CHIPDeviceVulkan::createContext() {
  // Backend::initializeImpl() creates the context.
  return nullptr;
}

CHIPDeviceVulkan::MappedBuffer
CHIPDeviceVulkan::createMappedBuffer(uint64_t Words) {
  VkBufferCreateInfo BI{};
  BI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  BI.size = Words * 8;
  BI.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  VmaAllocationCreateInfo AI{};
  AI.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  AI.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
             VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
  AI.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  VmaAllocationInfo Info{};
  MappedBuffer B;
  if (vmaCreateBuffer(Allocator_, &BI, &AI, &B.Buffer, &B.Allocation, &Info) !=
          VK_SUCCESS ||
      !Info.pMappedData)
    CHIPERR_LOG_AND_THROW("cannot allocate the host range table",
                          hipErrorOutOfMemory);
  B.Data = static_cast<uint64_t *>(Info.pMappedData);
  B.Words = Words;
  VkBufferDeviceAddressInfo Bdai{};
  Bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  Bdai.buffer = B.Buffer;
  B.Address = vkGetBufferDeviceAddress(LogicalDevice_, &Bdai);
  return B;
}

void CHIPDeviceVulkan::addHostRange(const void *Host, size_t Size,
                                    VkBuffer Buffer) {
  VkBufferDeviceAddressInfo Bdai{};
  Bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  Bdai.buffer = Buffer;
  uint64_t Base = reinterpret_cast<uint64_t>(Host);
  uint64_t Delta = vkGetBufferDeviceAddress(LogicalDevice_, &Bdai) - Base;
  std::lock_guard<std::mutex> Lock(HostRangeMtx_);
  HostRanges_[Base] = {Size, Delta};
  HostRangesDirty_ = true;
}

void CHIPDeviceVulkan::removeHostRange(const void *Host) {
  std::lock_guard<std::mutex> Lock(HostRangeMtx_);
  HostRangesDirty_ |= HostRanges_.erase(reinterpret_cast<uint64_t>(Host)) != 0;
}

void CHIPDeviceVulkan::syncHostRanges() {
  std::lock_guard<std::mutex> Lock(HostRangeMtx_);
  if (!HostRangesDirty_)
    return;
  // Running kernels read their table. Work behind a stream callback finishes
  // only after the callback, which may need the API lock held here.
  bool Idle = !InCallbackThread;
  if (Idle) {
    LOCK(Backend->CallbackQueueMtx);
    Idle = !CallbackRunning && Backend->CallbackQueue.empty();
  }
  std::unique_lock<std::mutex> SubmitLock(SubmitMtx_, std::defer_lock);
  if (Idle) {
    SubmitLock.lock();
    (void)vkQueueWaitIdle(ComputeQueue_);
    for (MappedBuffer &B : RetiredHostRangeTables_)
      vmaDestroyBuffer(Allocator_, B.Buffer, B.Allocation);
    RetiredHostRangeTables_.clear();
  }
  uint64_t Count = HostRanges_.size();
  if (!Idle || HostRangeTable_.Words < 3 + Count * 3) {
    MappedBuffer New = createMappedBuffer(3 + Count * 6);
    if (HostRangeTable_.Buffer != VK_NULL_HANDLE)
      RetiredHostRangeTables_.push_back(HostRangeTable_);
    HostRangeTable_ = New;
  }
  uint64_t *T = HostRangeTable_.Data + 2, End = 0;
  *T = Count;
  for (const auto &[Base, SizeDelta] : HostRanges_) {
    *++T = Base;
    *++T = SizeDelta.first;
    *++T = SizeDelta.second;
    End = std::max(End, Base + SizeDelta.first);
  }
  uint64_t Low = Count ? HostRanges_.begin()->first : 0;
  HostRangeTable_.Data[0] = Low;
  HostRangeTable_.Data[1] = End - Low;
  // Running kernels must not see the new table before its contents.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  HostRangeRoot_.Data[0] = HostRangeTable_.Address;
  HostRangesDirty_ = false;
}

void CHIPDeviceVulkan::populateDevicePropertiesImpl() {
  logTrace("CHIPDeviceVulkan->populateDevicePropertiesImpl()");

  // Total of the DEVICE_LOCAL heaps.
  VkPhysicalDeviceMemoryProperties MemProps{};
  vkGetPhysicalDeviceMemoryProperties(PhysicalDevice_, &MemProps);
  VkDeviceSize TotalDeviceLocal = 0;
  for (uint32_t i = 0; i < MemProps.memoryHeapCount; ++i) {
    if (MemProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      TotalDeviceLocal += MemProps.memoryHeaps[i].size;
  }

  uint32_t QFamCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(PhysicalDevice_, &QFamCount, nullptr);

  const VkPhysicalDeviceLimits &Limits = Properties_.limits;

  std::strncpy(HipDeviceProps_.name, Properties_.deviceName,
               sizeof(HipDeviceProps_.name) - 1);
  HipDeviceProps_.name[sizeof(HipDeviceProps_.name) - 1] = 0;

  MaxMallocSize_ = Limits.maxStorageBufferRange;
  HipDeviceProps_.totalGlobalMem = TotalDeviceLocal;
  // Dynamic shared memory arrays are at most ChipVulkanDynSharedBytes.
  HipDeviceProps_.sharedMemPerBlock = std::min<size_t>(
      Limits.maxComputeSharedMemorySize, ChipVulkanDynSharedBytes);
  HipDeviceProps_.maxThreadsPerBlock = Limits.maxComputeWorkGroupInvocations;
  HipDeviceProps_.maxThreadsDim[0] = Limits.maxComputeWorkGroupSize[0];
  HipDeviceProps_.maxThreadsDim[1] = Limits.maxComputeWorkGroupSize[1];
  HipDeviceProps_.maxThreadsDim[2] = Limits.maxComputeWorkGroupSize[2];
  // int fields; RADV reports UINT32_MAX, which would read as -1.
  for (int D = 0; D < 3; ++D)
    HipDeviceProps_.maxGridSize[D] = static_cast<int>(std::min<uint32_t>(
        Limits.maxComputeWorkGroupCount[D], INT32_MAX));

  // Vulkan does not report clock rates; use placeholders.
  HipDeviceProps_.clockRate = 1000 * 1000; // 1 GHz, kHz units.
  HipDeviceProps_.memoryClockRate = 1000;
  HipDeviceProps_.memoryBusWidth = 256;
  HipDeviceProps_.clockInstructionRate = 1000 * 1000;
  // clock64() reads the device clock, which ticks with the timestamps on RADV and NVIDIA.
  if (DeviceClock_ && Limits.timestampPeriod > 0.0f)
    HipDeviceProps_.clockRate = HipDeviceProps_.clockInstructionRate =
        static_cast<int>(1e6 / Limits.timestampPeriod);

  HipDeviceProps_.totalConstMem = Limits.maxStorageBufferRange;
  HipDeviceProps_.l2CacheSize = 0;
  HipDeviceProps_.regsPerBlock = 0; // No Vulkan analogue.

  HipDeviceProps_.warpSize =
      SubgroupProperties_.subgroupSize > 0
          ? static_cast<int>(SubgroupProperties_.subgroupSize)
          : CHIP_DEFAULT_WARP_SIZE;

  // Drivers leave the structs of extensions they lack zeroed.
  VkPhysicalDeviceShaderSMBuiltinsPropertiesNV NV{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
  VkPhysicalDeviceShaderCorePropertiesAMD AMD{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD, &NV};
  VkPhysicalDeviceProperties2 Props2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &AMD};
  vkGetPhysicalDeviceProperties2(PhysicalDevice_, &Props2);
  uint32_t ComputeUnits =
      NV.shaderSMCount + AMD.shaderEngineCount *
                             AMD.shaderArraysPerEngineCount *
                             AMD.computeUnitsPerShaderArray;
  // Other vendors report no count; use the queue family count.
  HipDeviceProps_.multiProcessorCount =
      static_cast<int>(ComputeUnits ? ComputeUnits : QFamCount);

  HipDeviceProps_.major = 2;
  HipDeviceProps_.minor = 0;
  HipDeviceProps_.computeMode = hipComputeModeDefault;
  HipDeviceProps_.arch = {};
  HipDeviceProps_.arch.hasGlobalInt32Atomics = 1;
  HipDeviceProps_.arch.hasSharedInt32Atomics = 1;
  HipDeviceProps_.arch.hasGlobalInt64Atomics = HasShaderInt64_ ? 1 : 0;
  HipDeviceProps_.arch.hasSharedInt64Atomics = HasShaderInt64_ ? 1 : 0;
  HipDeviceProps_.arch.hasDoubles = Features_.shaderFloat64 ? 1 : 0;
  HipDeviceProps_.arch.hasWarpBallot =
      (SubgroupProperties_.supportedOperations &
       VK_SUBGROUP_FEATURE_BALLOT_BIT)
          ? 1
          : 0;

  HipDeviceProps_.maxThreadsPerMultiProcessor =
      Limits.maxComputeWorkGroupInvocations;

  HipDeviceProps_.concurrentKernels = 1;
  HipDeviceProps_.pciDomainID = 0;
  HipDeviceProps_.pciBusID = 0x10;
  HipDeviceProps_.pciDeviceID = 0x40 + getDeviceId();
  HipDeviceProps_.isMultiGpuBoard = 0;
  HipDeviceProps_.canMapHostMemory = 1;
  HipDeviceProps_.integrated =
      Properties_.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0;
  HipDeviceProps_.maxSharedMemoryPerMultiProcessor =
      Limits.maxComputeSharedMemorySize;

  HipDeviceProps_.managedMemory = 1;
  HipDeviceProps_.directManagedMemAccessFromHost = 0;
  HipDeviceProps_.concurrentManagedAccess = 0;
  HipDeviceProps_.pageableMemoryAccess = 0;
  HipDeviceProps_.pageableMemoryAccessUsesHostPageTables = 0;

  HipDeviceProps_.cooperativeLaunch = 0;
  HipDeviceProps_.cooperativeMultiDeviceLaunch = 0;
  HipDeviceProps_.cooperativeMultiDeviceUnmatchedFunc = 0;
  HipDeviceProps_.cooperativeMultiDeviceUnmatchedGridDim = 0;
  HipDeviceProps_.cooperativeMultiDeviceUnmatchedBlockDim = 0;
  HipDeviceProps_.cooperativeMultiDeviceUnmatchedSharedMem = 0;

  HipDeviceProps_.memPitch = 1;
  HipDeviceProps_.textureAlignment = 1;
  HipDeviceProps_.texturePitchAlignment = 1;
  HipDeviceProps_.kernelExecTimeoutEnabled = 0;
  HipDeviceProps_.ECCEnabled = 0;
  HipDeviceProps_.asicRevision = 1;
  HipDeviceProps_.unifiedAddressing = 1;


  constexpr char ArchName[] = "vulkan";
  static_assert(sizeof(ArchName) <= sizeof(HipDeviceProps_.gcnArchName),
                "gcnArchName overflow");
  std::strncpy(HipDeviceProps_.gcnArchName, ArchName, sizeof(ArchName));
}

chipstar::Queue *CHIPDeviceVulkan::createQueue(chipstar::QueueFlags Flags,
                                               int Priority) {
  return new CHIPQueueVulkan(this, Flags, Priority);
}

chipstar::Queue *CHIPDeviceVulkan::createQueue(const uintptr_t * /*NH*/,
                                               int /*NumHandles*/) {
  CHIPERR_LOG_AND_THROW(
      "CHIPDeviceVulkan::createQueue(native): not implemented",
      hipErrorNotSupported);
}

chipstar::Texture *
CHIPDeviceVulkan::createTexture(const hipResourceDesc * /*ResDesc*/,
                                const hipTextureDesc * /*TexDesc*/,
                                const struct hipResourceViewDesc * /*RVD*/) {
  CHIPERR_LOG_AND_THROW(
      "Texture support not implemented in Vulkan backend yet",
      hipErrorNotSupported);
  return nullptr; // Unreachable; CHIPERR_LOG_AND_THROW always throws.
}

void CHIPDeviceVulkan::destroyTexture(chipstar::Texture *TextureObject) {
  delete TextureObject;
}

void CHIPDeviceVulkan::resetImpl() {
  // Waits for the device and empties the pipeline cache; the VkDevice stays.
  if (LogicalDevice_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(LogicalDevice_);
    if (PipelineCache_ != VK_NULL_HANDLE) {
      vkDestroyPipelineCache(LogicalDevice_, PipelineCache_, nullptr);
      VkPipelineCacheCreateInfo PCInfo{};
      PCInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
      VkResult R = vkCreatePipelineCache(LogicalDevice_, &PCInfo, nullptr,
                                         &PipelineCache_);
      if (R != VK_SUCCESS) {
        PipelineCache_ = VK_NULL_HANDLE;
        logError("vkCreatePipelineCache failed in resetImpl: {}",
                 static_cast<int>(R));
      }
    }
  }
}

chipstar::Module *CHIPDeviceVulkan::compile(const SPVModule &Src) {
  auto Mod = std::make_unique<CHIPModuleVulkan>(Src);
  Mod->compile(this);
  return Mod.release();
}

VkFence CHIPDeviceVulkan::acquireFence() {
  std::lock_guard<std::mutex> Lock(FencePoolMtx_);
  if (!FencePool_.empty()) {
    VkFence F = FencePool_.back();
    FencePool_.pop_back();
    vkResetFences(LogicalDevice_, 1, &F);
    return F;
  }
  VkFenceCreateInfo FInfo{};
  FInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence F = VK_NULL_HANDLE;
  VkResult R = vkCreateFence(LogicalDevice_, &FInfo, nullptr, &F);
  if (R != VK_SUCCESS) {
    CHIPERR_LOG_AND_THROW(std::string("vkCreateFence failed: ") +
                              std::to_string(static_cast<int>(R)),
                          hipErrorOutOfMemory);
  }
  return F;
}

void CHIPDeviceVulkan::releaseFence(VkFence F) {
  if (F == VK_NULL_HANDLE)
    return;
  std::lock_guard<std::mutex> Lock(FencePoolMtx_);
  vkResetFences(LogicalDevice_, 1, &F);
  FencePool_.push_back(F);
}

int32_t CHIPDeviceVulkan::acquireTimestampSlot() {
  if (TimestampQueryPool_ == VK_NULL_HANDLE)
    return -1;
  std::lock_guard<std::mutex> Lock(TimestampMtx_);
  if (TimestampFreeList_.empty())
    return -1;
  int32_t Slot = TimestampFreeList_.back();
  TimestampFreeList_.pop_back();
  vkResetQueryPool(LogicalDevice_, TimestampQueryPool_, static_cast<uint32_t>(Slot), 1);
  return Slot;
}

void CHIPDeviceVulkan::releaseTimestampSlot(int32_t Slot) {
  if (Slot < 0 || TimestampQueryPool_ == VK_NULL_HANDLE)
    return;
  std::lock_guard<std::mutex> Lock(TimestampMtx_);
  TimestampFreeList_.push_back(Slot);
}

// ============================================================================
// CHIPQueueVulkan
// ============================================================================

CHIPQueueVulkan::CHIPQueueVulkan(chipstar::Device *ChipDevice,
                                 chipstar::QueueFlags Flags, int Priority)
    : chipstar::Queue(ChipDevice, Flags, /*Priority=*/0),
      ChipDevice_(static_cast<CHIPDeviceVulkan *>(ChipDevice)),
      CmdBufferRing_(RingCapacity_, VK_NULL_HANDLE) {
  VkDevice Dev = ChipDevice_->getLogicalDevice();
  if (Dev == VK_NULL_HANDLE) {
    CHIPERR_LOG_AND_THROW(
        "CHIPQueueVulkan ctor called before CHIPDeviceVulkan logical device "
        "was created",
        hipErrorTbd);
  }

  VkCommandPoolCreateInfo PoolCI{};
  PoolCI.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  PoolCI.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                 VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  PoolCI.queueFamilyIndex = ChipDevice_->getComputeQueueFamilyIndex();
  checkVk(vkCreateCommandPool(Dev, &PoolCI, nullptr, &CommandPool_),
          "CHIPQueueVulkan: vkCreateCommandPool failed", hipErrorTbd);

  VkCommandBufferAllocateInfo CBAI{};
  CBAI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  CBAI.commandPool = CommandPool_;
  CBAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  CBAI.commandBufferCount = RingCapacity_;
  VkResult AllocR =
      vkAllocateCommandBuffers(Dev, &CBAI, CmdBufferRing_.data());
  if (AllocR != VK_SUCCESS) {
    vkDestroyCommandPool(Dev, CommandPool_, nullptr);
    CommandPool_ = VK_NULL_HANDLE;
    checkVk(AllocR, "CHIPQueueVulkan: vkAllocateCommandBuffers failed",
            hipErrorTbd);
  }

  VkSemaphoreTypeCreateInfo SemTypeCI{};
  SemTypeCI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  SemTypeCI.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  SemTypeCI.initialValue = 0;
  VkSemaphoreCreateInfo SemCI{};
  SemCI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  SemCI.pNext = &SemTypeCI;
  VkResult SemR = vkCreateSemaphore(Dev, &SemCI, nullptr, &TimelineSemaphore_);
  if (SemR != VK_SUCCESS) {
    vkFreeCommandBuffers(Dev, CommandPool_, RingCapacity_,
                         CmdBufferRing_.data());
    vkDestroyCommandPool(Dev, CommandPool_, nullptr);
    CommandPool_ = VK_NULL_HANDLE;
    checkVk(SemR, "CHIPQueueVulkan: vkCreateSemaphore (timeline) failed",
            hipErrorTbd);
  }

  VkFenceCreateInfo FenceCI{};
  FenceCI.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkResult FenceR = vkCreateFence(Dev, &FenceCI, nullptr, &FinishFence_);
  if (FenceR != VK_SUCCESS) {
    vkDestroySemaphore(Dev, TimelineSemaphore_, nullptr);
    TimelineSemaphore_ = VK_NULL_HANDLE;
    vkFreeCommandBuffers(Dev, CommandPool_, RingCapacity_,
                         CmdBufferRing_.data());
    vkDestroyCommandPool(Dev, CommandPool_, nullptr);
    CommandPool_ = VK_NULL_HANDLE;
    checkVk(FenceR, "CHIPQueueVulkan: vkCreateFence (FinishFence_) failed",
            hipErrorTbd);
  }

  // Every stream shares one VkQueue, so there is only one priority.
  (void)Priority;
}

CHIPQueueVulkan::~CHIPQueueVulkan() {
  {
    std::lock_guard<std::mutex> Lock(FailedSignalMtx);
    FailedSignalQueues.erase(this);
  }
  VkDevice Dev =
      ChipDevice_ ? ChipDevice_->getLogicalDevice() : VK_NULL_HANDLE;
  if (Dev == VK_NULL_HANDLE)
    return;

  VkQueue Q = ChipDevice_->getComputeQueue();
  if (Q != VK_NULL_HANDLE) {
    // vkQueueWaitIdle requires external synchronization of the VkQueue.
    std::unique_lock<std::mutex> SubmitLock(ChipDevice_->getSubmitMtx(),
                                            std::defer_lock);
    // Under a callback the queue cannot idle while a gate is closed; with
    // SubmitMtx held nothing is submitted behind a new one.
    while (true) {
      if (InCallbackThread)
        openCallbackGates();
      SubmitLock.lock();
      if (!InCallbackThread || allGatesOpen())
        break;
      SubmitLock.unlock();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    // Ignore the result; the device may already be lost.
    (void)vkQueueWaitIdle(Q);
  }

  if (FinishFence_ != VK_NULL_HANDLE) {
    vkDestroyFence(Dev, FinishFence_, nullptr);
    FinishFence_ = VK_NULL_HANDLE;
  }
  // Wait out a monitor thread still inside vkSignalSemaphore.
  { std::lock_guard<std::mutex> SignalDone(QueueOpMtx_); }
  if (TimelineSemaphore_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(Dev, TimelineSemaphore_, nullptr);
    TimelineSemaphore_ = VK_NULL_HANDLE;
  }
  if (CommandPool_ != VK_NULL_HANDLE) {
    vkDestroyCommandPool(Dev, CommandPool_, nullptr);
    CommandPool_ = VK_NULL_HANDLE;
  }
  if (DescPool_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(Dev, DescPool_, nullptr);
    DescPool_ = VK_NULL_HANDLE;
  }
  for (auto &Retired : RetiredDescPools_)
    vkDestroyDescriptorPool(Dev, Retired.first, nullptr);
  VmaAllocator Alloc = ChipDevice_->getAllocator();
  for (auto &Retired : RetiredLocalMem_)
    vmaDestroyBuffer(Alloc, Retired.first.Buffer, Retired.first.Allocation);
  if (LocalMem_.Buffer != VK_NULL_HANDLE)
    vmaDestroyBuffer(Alloc, LocalMem_.Buffer, LocalMem_.Allocation);
}

void CHIPQueueVulkan::recordEvent(chipstar::Event *Event) {
  auto *EvVk = static_cast<CHIPEventVulkan *>(Event);
  if (EvVk == nullptr)
    CHIPERR_LOG_AND_THROW("CHIPQueueVulkan::recordEvent: null event",
                          hipErrorInvalidValue);
  if (EvVk->isIpcOpened())
    CHIPERR_LOG_AND_THROW("Recording an opened IPC event is not supported",
                          hipErrorNotSupported);
  auto CmdLock = lockCmdRecord();

  // Re-recording: the previous recording's fence and slot must be free.
  if (EvVk->getEventStatus() != EVENT_STATUS_INIT) {
    EvVk->wait();
    if (VkFence F = EvVk->getFence())
      vkResetFences(ChipDevice_->getLogicalDevice(), 1, &F);
    ChipDevice_->releaseTimestampSlot(EvVk->getTimestampSlot());
  }

  int32_t Slot = ChipDevice_->acquireTimestampSlot();
  EvVk->setTimestampSlot(Slot);
  // A failed record leaves nothing to write the slot; after device loss the
  // submit still counts as pending, so the slot stays out of the free list.
  auto CheckRecord = [&](VkResult R, const char *Msg) {
    if (R != VK_SUCCESS) {
      if (R != VK_ERROR_DEVICE_LOST)
        ChipDevice_->releaseTimestampSlot(Slot);
      EvVk->setTimestampSlot(-1);
    }
    checkVk(R, Msg, hipErrorTbd);
  };

  // getElapsedTime() falls back to this without a timestamp slot.
  EvVk->getHostTimestamp() = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());

  VkCommandBuffer Cb = acquireCmdBuffer();
  VkCommandBufferBeginInfo BI{};
  BI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  BI.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  CheckRecord(vkBeginCommandBuffer(Cb, &BI),
              "CHIPQueueVulkan::recordEvent: vkBeginCommandBuffer failed");

  if (Slot >= 0 && ChipDevice_->getTimestampQueryPool() != VK_NULL_HANDLE) {
    // A query must be reset before vkCmdWriteTimestamp writes it.
    vkCmdResetQueryPool(Cb, ChipDevice_->getTimestampQueryPool(),
                        static_cast<uint32_t>(Slot), 1);
    vkCmdWriteTimestamp(Cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        ChipDevice_->getTimestampQueryPool(),
                        static_cast<uint32_t>(Slot));
  }

  CheckRecord(vkEndCommandBuffer(Cb),
              "CHIPQueueVulkan::recordEvent: vkEndCommandBuffer failed");

  uint64_t WaitTimelineVal = 0, SignalTimelineVal = 0;
  // An exported IPC event also signals its own semaphore.
  VkSemaphore SignalSems[2] = {TimelineSemaphore_, EvVk->getIpcSemaphore()};
  uint64_t SignalVals[2] = {0, 0};
  uint32_t NumSignals = 1;
  if (SignalSems[1] != VK_NULL_HANDLE) {
    SignalVals[1] = EvVk->nextIpcValue();
    NumSignals = 2;
  }

  // Waits for the previous value, which may be a pending stream callback's.
  VkPipelineStageFlags WaitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  uint32_t NumWaits = 1;
  VkTimelineSemaphoreSubmitInfo TsSubmit{};
  TsSubmit.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  TsSubmit.waitSemaphoreValueCount = NumWaits;
  TsSubmit.pWaitSemaphoreValues = &WaitTimelineVal;
  TsSubmit.signalSemaphoreValueCount = NumSignals;
  TsSubmit.pSignalSemaphoreValues = SignalVals;

  VkSubmitInfo Submit{};
  Submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  Submit.pNext = &TsSubmit;
  Submit.waitSemaphoreCount = NumWaits;
  Submit.pWaitSemaphores = &TimelineSemaphore_;
  Submit.pWaitDstStageMask = &WaitStage;
  Submit.commandBufferCount = 1;
  Submit.pCommandBuffers = &Cb;
  Submit.signalSemaphoreCount = NumSignals;
  Submit.pSignalSemaphores = SignalSems;

  VkFence SignalFence = EvVk->getFence();
  if (SignalFence == VK_NULL_HANDLE) {
    SignalFence = FinishFence_;
    (void)vkResetFences(ChipDevice_->getLogicalDevice(), 1, &SignalFence);
  }

  {
    std::lock_guard<std::mutex> Lock(QueueOpMtx_);
    WaitTimelineVal = TimelineValue_;
    SignalTimelineVal = TimelineValue_ + 1;
    SignalVals[0] = SignalTimelineVal;
    // vkQueueSubmit requires external synchronization of the VkQueue.
    std::lock_guard<std::mutex> SubmitLock(ChipDevice_->getSubmitMtx());
    VkResult R =
        vkQueueSubmit(ChipDevice_->getComputeQueue(), 1, &Submit, SignalFence);
    noteSubmit(R, Cb, SignalTimelineVal);
    CheckRecord(R, "CHIPQueueVulkan::recordEvent: vkQueueSubmit failed");
  }
  if (NumSignals == 2)
    EvVk->publishIpcValue(SignalVals[1]);

  IsEmptyQueue_.store(false);
  EvVk->setRecording();
  // hipStreamWaitEvent waits on an event's dependencies; the marker signals
  // once everything submitted before the record has completed.
  CmdLock.unlock();
  Event->addDependency(enqueueMarkerImpl());
}

// Staging buffers of host transfers, freed once their event's fence signals.
namespace {

struct VulkanPendingStaging {
  VmaAllocator Allocator = VK_NULL_HANDLE;
  VkBuffer Buffer = VK_NULL_HANDLE;
  VmaAllocation Allocation = VK_NULL_HANDLE;
  std::shared_ptr<chipstar::Event> SignalEvent;
};

inline std::mutex &i8StagingMtx() {
  // Never destroyed: exit handlers still lock it.
  static auto *Mtx = new std::mutex;
  return *Mtx;
}

inline std::list<VulkanPendingStaging> &i8PendingStagings() {
  // Never destroyed: exit handlers still drain it.
  static auto *List = new std::list<VulkanPendingStaging>;
  return *List;
}

// Frees the staging buffers whose fence has signalled.
inline void i8DrainCompletedStagings(VkDevice Dev) {
  std::lock_guard<std::mutex> Lock(i8StagingMtx());
  auto &List = i8PendingStagings();
  auto It = List.begin();
  while (It != List.end()) {
    auto *Ev = static_cast<CHIPEventVulkan *>(It->SignalEvent.get());
    VkFence F = Ev ? Ev->getFence() : VK_NULL_HANDLE;
    bool Done = (F == VK_NULL_HANDLE) || Dev == VK_NULL_HANDLE ||
                vkGetFenceStatus(Dev, F) == VK_SUCCESS;
    if (Done) {
      if (It->Allocator != VK_NULL_HANDLE && It->Buffer != VK_NULL_HANDLE)
        vmaDestroyBuffer(It->Allocator, It->Buffer, It->Allocation);
      It = List.erase(It);
    } else {
      ++It;
    }
  }
}

// Owns a staging buffer until handed to the pending list; the handover cannot
// allocate.
struct StagingGuard {
  std::list<VulkanPendingStaging> Node{1};
  void own(VmaAllocator Allocator, VkBuffer Buffer, VmaAllocation Allocation) {
    auto &N = Node.front();
    N.Allocator = Allocator;
    N.Buffer = Buffer;
    N.Allocation = Allocation;
  }
  void handOver(std::shared_ptr<chipstar::Event> Event) {
    Node.front().SignalEvent = std::move(Event);
    std::lock_guard<std::mutex> Lock(i8StagingMtx());
    i8PendingStagings().splice(i8PendingStagings().end(), Node);
  }
  ~StagingGuard() {
    if (!Node.empty() && Node.front().Buffer != VK_NULL_HANDLE)
      vmaDestroyBuffer(Node.front().Allocator, Node.front().Buffer,
                       Node.front().Allocation);
  }
};

// A persistently mapped, host coherent staging buffer.
inline bool i8AllocateStagingBuffer(VmaAllocator Allocator, size_t Size,
                                    VkBufferUsageFlags UsageFlags,
                                    VkBuffer &BufOut, VmaAllocation &AllocOut,
                                    void *&MappedOut) {
  VkBufferCreateInfo Info{};
  Info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  Info.size = Size;
  Info.usage = UsageFlags;
  Info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo AllocInfo{};
  AllocInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;
  AllocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  AllocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;

  VmaAllocationInfo Result{};
  VkResult Status = vmaCreateBuffer(Allocator, &Info, &AllocInfo, &BufOut,
                                    &AllocOut, &Result);
  if (Status != VK_SUCCESS || BufOut == VK_NULL_HANDLE ||
      Result.pMappedData == nullptr)
    return false;
  MappedOut = Result.pMappedData;
  return true;
}

// Repeats Pattern over Dst; vkCmdFillBuffer only takes 4-byte patterns.
inline void i8TilePattern(void *Dst, size_t TotalSize, const void *Pattern,
                          size_t PatternSize) {
  auto *DstBytes = static_cast<uint8_t *>(Dst);
  const auto *PatBytes = static_cast<const uint8_t *>(Pattern);
  for (size_t i = 0; i < TotalSize; ++i)
    DstBytes[i] = PatBytes[i % PatternSize];
}

// The VkBuffer containing Ptr and Ptr's offset in it, or VK_NULL_HANDLE for
// host memory; IsMappedAlloc when the host can access it directly.
inline VkBuffer i8LookupVkBuffer(CHIPContextVulkan *Ctx, const void *Ptr,
                                 bool &IsMappedAlloc, VkDeviceSize &OffsetOut) {
  IsMappedAlloc = false;
  OffsetOut = 0;
  if (!Ctx || !Ptr)
    return VK_NULL_HANDLE;
  size_t Offset = 0;
  const auto *Entry = Ctx->getDevPtrEntryContaining(Ptr, Offset);
  if (!Entry)
    return VK_NULL_HANDLE;
  OffsetOut = static_cast<VkDeviceSize>(Offset);
  IsMappedAlloc = Entry->AllocInfo.pMappedData != nullptr;
  return Entry->Buffer;
}

// Throw hipErrorInvalidValue when [Ptr, Ptr + Size) runs past the end of the
// registered allocation containing Ptr (unregistered host memory is fine).
inline void i8CheckFitsAllocation(CHIPContextVulkan *Ctx, const void *Ptr,
                                  size_t Size) {
  size_t Offset = 0;
  const auto *Entry = Ctx ? Ctx->getDevPtrEntryContaining(Ptr, Offset) : nullptr;
  if (Entry && Size > Entry->Size - Offset)
    CHIPERR_LOG_AND_THROW("Access exceeds the allocation", hipErrorInvalidValue);
}

inline VkCommandBuffer i8BeginCmdBuffer(CHIPQueueVulkan *Q) {
  VkCommandBuffer Cmd = Q->acquireCmdBuffer();
  VkCommandBufferBeginInfo BI{};
  BI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  BI.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkResult R = vkBeginCommandBuffer(Cmd, &BI);
  if (R != VK_SUCCESS)
    CHIPERR_LOG_AND_THROW(
        std::string("vkBeginCommandBuffer failed VkResult=") +
            std::to_string(static_cast<int>(R)),
        hipErrorRuntimeMemory);
  return Cmd;
}

inline void i8EndCmdBuffer(VkCommandBuffer Cmd) {
  // Make transfer writes visible to the host and later commands on any stream.
  VkMemoryBarrier Barrier{};
  Barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  Barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  Barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT |
                          VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
                           VK_PIPELINE_STAGE_HOST_BIT,
                       0, 1, &Barrier, 0, nullptr, 0, nullptr);
  VkResult R = vkEndCommandBuffer(Cmd);
  if (R != VK_SUCCESS)
    CHIPERR_LOG_AND_THROW(
        std::string("vkEndCommandBuffer failed VkResult=") +
            std::to_string(static_cast<int>(R)),
        hipErrorRuntimeMemory);
}

} // namespace

// ----------------------------------------------------------------------------
// memCopyAsyncImpl: a copy between two VkBuffers runs on the GPU. Host side
// copies are host to host and copies between a mapped allocation and
// unregistered host memory, plus mapped to mapped on the callback thread.
// ----------------------------------------------------------------------------
void CHIPQueueVulkan::waitSubmitted() {
  // In a callback the work before it is done, and later work waits for it.
  if (InCallbackThread)
    return;
  // Through submitWithEvent, so the other streams' work this one must follow
  // (the legacy default stream) completes too.
  VkCommandBuffer Cmd = i8BeginCmdBuffer(this);
  i8EndCmdBuffer(Cmd);
  submitWithEvent(Cmd, {})->wait();
}

std::shared_ptr<chipstar::Event>
CHIPQueueVulkan::memCopyAsyncImpl(void *Dst, const void *Src, size_t Size,
                                  hipMemcpyKind Kind) {
  auto CmdLock = lockCmdRecord();
  CHIPContextVulkan *Ctx = getContext();
  CHIPDeviceVulkan *Dev = getVulkanDevice();
  VkDevice VkDev = Dev ? Dev->getLogicalDevice() : VK_NULL_HANDLE;
  VmaAllocator Allocator = Dev ? Dev->getAllocator() : VK_NULL_HANDLE;
  i8DrainCompletedStagings(VkDev);

  IsEmptyQueue_.store(false);

  if (Dst == Src || Size == 0) {
    logTrace("CHIPQueueVulkan::memCopyAsync no-op (Dst==Src or Size==0)");
    {
      VkCommandBuffer EmptyCmd = i8BeginCmdBuffer(this);
      i8EndCmdBuffer(EmptyCmd);
      return submitWithEvent(EmptyCmd, {});
    }
  }

  bool DstIsMapped = false, SrcIsMapped = false;
  VkDeviceSize DstOffset = 0, SrcOffset = 0;
  VkBuffer DstBuf = i8LookupVkBuffer(Ctx, Dst, DstIsMapped, DstOffset);
  VkBuffer SrcBuf = i8LookupVkBuffer(Ctx, Src, SrcIsMapped, SrcOffset);
  i8CheckFitsAllocation(Ctx, Dst, Size);
  i8CheckFitsAllocation(Ctx, Src, Size);

  if (Kind == hipMemcpyDefault) {
    if (DstBuf != VK_NULL_HANDLE && SrcBuf != VK_NULL_HANDLE)
      Kind = hipMemcpyDeviceToDevice;
    else if (DstBuf != VK_NULL_HANDLE)
      Kind = hipMemcpyHostToDevice;
    else if (SrcBuf != VK_NULL_HANDLE)
      Kind = hipMemcpyDeviceToHost;
    else
      Kind = hipMemcpyHostToHost;
  }
  // H2D or D2H with both sides in VkBuffers: copy in stream order.
  if (!InCallbackThread &&
      (Kind == hipMemcpyHostToDevice || Kind == hipMemcpyDeviceToHost) &&
      DstBuf != VK_NULL_HANDLE && SrcBuf != VK_NULL_HANDLE)
    Kind = hipMemcpyDeviceToDevice;

  // Host side copy, then an empty command buffer for the event. The callback
  // thread's finish() does not wait, so it also copies mapped to mapped here.
  if (Kind == hipMemcpyHostToHost ||
      (Kind == hipMemcpyHostToDevice && DstIsMapped) ||
      (Kind == hipMemcpyDeviceToHost && SrcIsMapped) ||
      (InCallbackThread && Kind == hipMemcpyDeviceToDevice && DstIsMapped &&
       SrcIsMapped)) {
    logTrace("CHIPQueueVulkan::memCopyAsync host-side memcpy {} -> {} / {} B",
             Src, Dst, Size);
    waitSubmitted();
    std::memcpy(Dst, Src, Size);
    {
      VkCommandBuffer EmptyCmd = i8BeginCmdBuffer(this);
      i8EndCmdBuffer(EmptyCmd);
      return submitWithEvent(EmptyCmd, {});
    }
  }

  switch (Kind) {
  case hipMemcpyDeviceToDevice:
    if (DstBuf == VK_NULL_HANDLE || SrcBuf == VK_NULL_HANDLE)
      CHIPERR_LOG_AND_THROW("memCopyAsync D2D: both pointers must be device",
                            hipErrorInvalidValue);
    break;
  case hipMemcpyHostToDevice:
    if (DstBuf == VK_NULL_HANDLE)
      CHIPERR_LOG_AND_THROW("memCopyAsync H2D: destination is not a device "
                            "pointer registered with this context",
                            hipErrorInvalidValue);
    break;
  case hipMemcpyDeviceToHost:
    if (SrcBuf == VK_NULL_HANDLE)
      CHIPERR_LOG_AND_THROW("memCopyAsync D2H: source is not a device "
                            "pointer registered with this context",
                            hipErrorInvalidValue);
    break;
  default:
    CHIPERR_LOG_AND_THROW("memCopyAsync: unsupported hipMemcpyKind",
                          hipErrorInvalidValue);
  }

  VkCommandBuffer Cmd = i8BeginCmdBuffer(this);

  if (Kind == hipMemcpyDeviceToDevice) {
    VkBufferCopy Region{};
    Region.srcOffset = SrcOffset;
    Region.dstOffset = DstOffset;
    Region.size = Size;
    vkCmdCopyBuffer(Cmd, SrcBuf, DstBuf, 1, &Region);
    i8EndCmdBuffer(Cmd);
    auto Ev = submitWithEvent(Cmd, {});
    logTrace("CHIPQueueVulkan::memCopyAsync D2D {} -> {} / {} B", Src, Dst,
             Size);
    return Ev;
  }

  if (Allocator == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("memCopyAsync: VMA allocator not initialized",
                          hipErrorRuntimeMemory);

  VkBuffer Staging = VK_NULL_HANDLE;
  VmaAllocation StagingAlloc = VK_NULL_HANDLE;
  void *StagingMapped = nullptr;
  VkBufferUsageFlags UsageFlags = (Kind == hipMemcpyHostToDevice)
                                      ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                      : VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  StagingGuard Guard;
  if (!i8AllocateStagingBuffer(Allocator, Size, UsageFlags, Staging,
                               StagingAlloc, StagingMapped))
    CHIPERR_LOG_AND_THROW(
        "memCopyAsync: failed to allocate host-visible staging buffer",
        hipErrorOutOfMemory);
  Guard.own(Allocator, Staging, StagingAlloc);

  if (Kind == hipMemcpyHostToDevice) {
    std::memcpy(StagingMapped, Src, Size);
    VkBufferCopy Region{};
    Region.srcOffset = 0;
    Region.dstOffset = DstOffset;
    Region.size = Size;
    vkCmdCopyBuffer(Cmd, Staging, DstBuf, 1, &Region);
    i8EndCmdBuffer(Cmd);
    auto Ev = submitWithEvent(Cmd, {});
    Guard.handOver(Ev);
    logTrace("CHIPQueueVulkan::memCopyAsync H2D {} -> {} / {} B (staged)", Src,
             Dst, Size);
    return Ev;
  }

  // Device to host waits: only the host can copy out of the staging buffer.
  {
    VkBufferCopy Region{};
    Region.srcOffset = SrcOffset;
    Region.dstOffset = 0;
    Region.size = Size;
    vkCmdCopyBuffer(Cmd, SrcBuf, Staging, 1, &Region);
    i8EndCmdBuffer(Cmd);
    auto Ev = submitWithEvent(Cmd, {});

    auto *EvVk = static_cast<CHIPEventVulkan *>(Ev.get());
    VkFence F = EvVk ? EvVk->getFence() : VK_NULL_HANDLE;
    if (F != VK_NULL_HANDLE && VkDev != VK_NULL_HANDLE) {
      VkResult WaitRes = waitGated([&](uint64_t T) {
        return vkWaitForFences(VkDev, 1, &F, VK_TRUE, T);
      });
      if (WaitRes != VK_SUCCESS) {
        // Only device loss ends the device's use of the buffer.
        if (WaitRes != VK_ERROR_DEVICE_LOST)
          Guard.handOver(Ev);
        CHIPERR_LOG_AND_THROW(
            std::string("memCopyAsync D2H: vkWaitForFences failed VkResult=") +
                std::to_string(static_cast<int>(WaitRes)),
            hipErrorRuntimeMemory);
      }
    }
    std::memcpy(Dst, StagingMapped, Size);
    logTrace("CHIPQueueVulkan::memCopyAsync D2H {} -> {} / {} B (staged)", Src,
             Dst, Size);
    return Ev;
  }
}

// ----------------------------------------------------------------------------
// memFillAsyncImpl: vkCmdFillBuffer for an aligned 1 or 4 byte pattern, else a
// copy from a staging buffer holding the repeated pattern.
// ----------------------------------------------------------------------------
std::shared_ptr<chipstar::Event>
CHIPQueueVulkan::memFillAsyncImpl(void *Dst, size_t Size, const void *Pattern,
                                  size_t PatternSize) {
  auto CmdLock = lockCmdRecord();
  CHIPContextVulkan *Ctx = getContext();
  CHIPDeviceVulkan *Dev = getVulkanDevice();
  VkDevice VkDev = Dev ? Dev->getLogicalDevice() : VK_NULL_HANDLE;
  VmaAllocator Allocator = Dev ? Dev->getAllocator() : VK_NULL_HANDLE;
  i8DrainCompletedStagings(VkDev);

  IsEmptyQueue_.store(false);

  if (PatternSize == 0)
    CHIPERR_LOG_AND_THROW("memFillAsync: PatternSize must be > 0",
                          hipErrorInvalidValue);

  bool DstIsMapped = false;
  VkDeviceSize DstOffset = 0;
  VkBuffer DstBuf = i8LookupVkBuffer(Ctx, Dst, DstIsMapped, DstOffset);
  i8CheckFitsAllocation(Ctx, Dst, Size);

  // Host memory, or mapped memory on the callback thread.
  if (DstBuf == VK_NULL_HANDLE || (InCallbackThread && DstIsMapped)) {
    if (DstBuf == VK_NULL_HANDLE && !Dev->AllocTracker->getAllocInfo(Dst))
      CHIPERR_LOG_AND_THROW("memFillAsync: pointer is not a HIP allocation",
                            hipErrorInvalidValue);
    waitSubmitted();
    logTrace("CHIPQueueVulkan::memFillAsync host-side fill {} / {} B (pat {})",
             Dst, Size, PatternSize);
    i8TilePattern(Dst, Size, Pattern, PatternSize);
    {
      VkCommandBuffer EmptyCmd = i8BeginCmdBuffer(this);
      i8EndCmdBuffer(EmptyCmd);
      return submitWithEvent(EmptyCmd, {});
    }
  }

  if (Size == 0)
    {
      VkCommandBuffer EmptyCmd = i8BeginCmdBuffer(this);
      i8EndCmdBuffer(EmptyCmd);
      return submitWithEvent(EmptyCmd, {});
    }

  VkCommandBuffer Cmd = i8BeginCmdBuffer(this);

  // vkCmdFillBuffer requires dstOffset and size to be multiples of 4.
  if ((PatternSize == 4 || PatternSize == 1) && (Size % 4) == 0 &&
      (DstOffset % 4) == 0) {
    uint32_t Value = 0;
    std::memcpy(&Value, Pattern, PatternSize);
    if (PatternSize == 1) {
      Value |= Value << 8;
      Value |= Value << 16;
    }
    vkCmdFillBuffer(Cmd, DstBuf, DstOffset, Size, Value);
    i8EndCmdBuffer(Cmd);
    auto Ev = submitWithEvent(Cmd, {});
    logTrace(
        "CHIPQueueVulkan::memFillAsync vkCmdFillBuffer {} / {} B (value=0x{:x})",
        Dst, Size, Value);
    return Ev;
  }

  if (Allocator == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("memFillAsync: VMA allocator not initialized",
                          hipErrorRuntimeMemory);

  VkBuffer Staging = VK_NULL_HANDLE;
  VmaAllocation StagingAlloc = VK_NULL_HANDLE;
  void *StagingMapped = nullptr;
  StagingGuard Guard;
  if (!i8AllocateStagingBuffer(Allocator, Size,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Staging,
                               StagingAlloc, StagingMapped))
    CHIPERR_LOG_AND_THROW("memFillAsync: failed to allocate staging buffer",
                          hipErrorOutOfMemory);
  Guard.own(Allocator, Staging, StagingAlloc);

  i8TilePattern(StagingMapped, Size, Pattern, PatternSize);
  VkBufferCopy Region{};
  Region.srcOffset = 0;
  Region.dstOffset = DstOffset;
  Region.size = Size;
  vkCmdCopyBuffer(Cmd, Staging, DstBuf, 1, &Region);
  i8EndCmdBuffer(Cmd);
  auto Ev = submitWithEvent(Cmd, {});
  Guard.handOver(Ev);
  logTrace(
      "CHIPQueueVulkan::memFillAsync staged-tile {} / {} B (PatternSize={})",
      Dst, Size, PatternSize);
  return Ev;
}

std::shared_ptr<chipstar::Event> CHIPQueueVulkan::memCopy2DAsyncImpl(
    void *Dst, size_t DPitch, const void *Src, size_t SPitch, size_t Width,
    size_t Height, hipMemcpyKind Kind) {
  UNIMPLEMENTED(nullptr);
}

std::shared_ptr<chipstar::Event> CHIPQueueVulkan::memCopy3DAsyncImpl(
    void *Dst, size_t DPitch, size_t DSPitch, const void *Src, size_t SPitch,
    size_t SSPitch, size_t Width, size_t Height, size_t Depth,
    hipMemcpyKind Kind) {
  UNIMPLEMENTED(nullptr);
}

// ----------------------------------------------------------------------------
// memFillAsync2D: one submit for all rows.
// ----------------------------------------------------------------------------
void CHIPQueueVulkan::memFillAsync2D(void *Dst, size_t Pitch, int Value,
                                     size_t Width, size_t Height) {
  if (Width == 0 || Height == 0)
    return;

  auto CmdLock = lockCmdRecord();
  CHIPContextVulkan *Ctx = getContext();
  CHIPDeviceVulkan *Dev = getVulkanDevice();
  VkDevice VkDev = Dev ? Dev->getLogicalDevice() : VK_NULL_HANDLE;
  VmaAllocator Allocator = Dev ? Dev->getAllocator() : VK_NULL_HANDLE;
  i8DrainCompletedStagings(VkDev);
  IsEmptyQueue_.store(false);

  bool DstIsMapped = false;
  VkDeviceSize DstOffset = 0;
  VkBuffer DstBuf = i8LookupVkBuffer(Ctx, Dst, DstIsMapped, DstOffset);

  if (DstBuf == VK_NULL_HANDLE || (InCallbackThread && DstIsMapped)) {
    waitSubmitted();
    unsigned char Byte = static_cast<unsigned char>(Value);
    for (size_t R = 0; R < Height; ++R) {
      void *Row = static_cast<uint8_t *>(Dst) + R * Pitch;
      std::memset(Row, Byte, Width);
    }
    VkCommandBuffer EmptyCmd = i8BeginCmdBuffer(this);
    i8EndCmdBuffer(EmptyCmd);
    auto Ev = submitWithEvent(EmptyCmd, {});
    Ev->Msg = "memFillAsync2D";
    return;
  }

  VkCommandBuffer Cmd = i8BeginCmdBuffer(this);

  // vkCmdFillBuffer requires dstOffset and size to be multiples of 4.
  if ((Width % 4) == 0 && (Pitch % 4) == 0 && (DstOffset % 4) == 0) {
    unsigned char Byte = static_cast<unsigned char>(Value);
    uint32_t Word = static_cast<uint32_t>(Byte);
    Word |= Word << 8;
    Word |= Word << 16;
    for (size_t R = 0; R < Height; ++R)
      vkCmdFillBuffer(Cmd, DstBuf, DstOffset + R * Pitch, Width, Word);
    i8EndCmdBuffer(Cmd);
    auto Ev = submitWithEvent(Cmd, {});
    Ev->Msg = "memFillAsync2D";
    return;
  }

  // Otherwise copy one staged row into every row.
  if (Allocator == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("memFillAsync2D: VMA allocator not initialized",
                          hipErrorRuntimeMemory);

  VkBuffer Staging = VK_NULL_HANDLE;
  VmaAllocation StagingAlloc = VK_NULL_HANDLE;
  void *StagingMapped = nullptr;
  StagingGuard Guard;
  if (!i8AllocateStagingBuffer(Allocator, Width,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Staging,
                               StagingAlloc, StagingMapped))
    CHIPERR_LOG_AND_THROW("memFillAsync2D: failed to allocate staging buffer",
                          hipErrorOutOfMemory);
  Guard.own(Allocator, Staging, StagingAlloc);
  unsigned char Byte = static_cast<unsigned char>(Value);
  std::memset(StagingMapped, Byte, Width);

  std::vector<VkBufferCopy> Regions;
  Regions.reserve(Height);
  for (size_t R = 0; R < Height; ++R) {
    VkBufferCopy Reg{};
    Reg.srcOffset = 0;
    Reg.dstOffset = DstOffset + R * Pitch;
    Reg.size = Width;
    Regions.push_back(Reg);
  }
  vkCmdCopyBuffer(Cmd, Staging, DstBuf, static_cast<uint32_t>(Regions.size()),
                  Regions.data());
  i8EndCmdBuffer(Cmd);
  auto Ev = submitWithEvent(Cmd, {});
  Guard.handOver(Ev);
  Ev->Msg = "memFillAsync2D";
}

// ----------------------------------------------------------------------------
// memFillAsync3D: as memFillAsync2D, over Depth * Height rows.
// ----------------------------------------------------------------------------
void CHIPQueueVulkan::memFillAsync3D(hipPitchedPtr PitchedDevPtr, int Value,
                                     hipExtent Extent) {
  const size_t Width = Extent.width;
  const size_t Height = Extent.height;
  const size_t Depth = Extent.depth;
  if (Width == 0 || Height == 0 || Depth == 0)
    return;

  auto CmdLock = lockCmdRecord();

  void *Dst = PitchedDevPtr.ptr;
  const size_t Pitch = PitchedDevPtr.pitch;
  const size_t SlicePitch = Pitch * PitchedDevPtr.ysize;

  CHIPContextVulkan *Ctx = getContext();
  CHIPDeviceVulkan *Dev = getVulkanDevice();
  VkDevice VkDev = Dev ? Dev->getLogicalDevice() : VK_NULL_HANDLE;
  VmaAllocator Allocator = Dev ? Dev->getAllocator() : VK_NULL_HANDLE;
  i8DrainCompletedStagings(VkDev);
  IsEmptyQueue_.store(false);

  bool DstIsMapped = false;
  VkDeviceSize DstOffset = 0;
  VkBuffer DstBuf = i8LookupVkBuffer(Ctx, Dst, DstIsMapped, DstOffset);

  if (DstBuf == VK_NULL_HANDLE || (InCallbackThread && DstIsMapped)) {
    waitSubmitted();
    unsigned char Byte = static_cast<unsigned char>(Value);
    for (size_t S = 0; S < Depth; ++S)
      for (size_t R = 0; R < Height; ++R) {
        void *Row = static_cast<uint8_t *>(Dst) + S * SlicePitch + R * Pitch;
        std::memset(Row, Byte, Width);
      }
    VkCommandBuffer EmptyCmd = i8BeginCmdBuffer(this);
    i8EndCmdBuffer(EmptyCmd);
    auto Ev = submitWithEvent(EmptyCmd, {});
    Ev->Msg = "memFillAsync3D";
    return;
  }

  VkCommandBuffer Cmd = i8BeginCmdBuffer(this);

  if ((Width % 4) == 0 && (Pitch % 4) == 0 && (DstOffset % 4) == 0 &&
      (SlicePitch % 4) == 0) {
    unsigned char Byte = static_cast<unsigned char>(Value);
    uint32_t Word = static_cast<uint32_t>(Byte);
    Word |= Word << 8;
    Word |= Word << 16;
    // One fill per contiguous slice, or for the whole contiguous volume.
    const bool RowsContig = (Pitch == Width);
    const bool SlicesContig = RowsContig && (SlicePitch == Height * Pitch);
    if (SlicesContig) {
      vkCmdFillBuffer(Cmd, DstBuf, DstOffset, Width * Height * Depth, Word);
    } else if (RowsContig) {
      for (size_t S = 0; S < Depth; ++S)
        vkCmdFillBuffer(Cmd, DstBuf, DstOffset + S * SlicePitch,
                        Width * Height, Word);
    } else {
      for (size_t S = 0; S < Depth; ++S)
        for (size_t R = 0; R < Height; ++R)
          vkCmdFillBuffer(Cmd, DstBuf,
                          DstOffset + S * SlicePitch + R * Pitch, Width, Word);
    }
    i8EndCmdBuffer(Cmd);
    auto Ev = submitWithEvent(Cmd, {});
    Ev->Msg = "memFillAsync3D";
    return;
  }

  if (Allocator == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW("memFillAsync3D: VMA allocator not initialized",
                          hipErrorRuntimeMemory);

  VkBuffer Staging = VK_NULL_HANDLE;
  VmaAllocation StagingAlloc = VK_NULL_HANDLE;
  void *StagingMapped = nullptr;
  StagingGuard Guard;
  if (!i8AllocateStagingBuffer(Allocator, Width,
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Staging,
                               StagingAlloc, StagingMapped))
    CHIPERR_LOG_AND_THROW("memFillAsync3D: failed to allocate staging buffer",
                          hipErrorOutOfMemory);
  Guard.own(Allocator, Staging, StagingAlloc);
  unsigned char Byte = static_cast<unsigned char>(Value);
  std::memset(StagingMapped, Byte, Width);

  std::vector<VkBufferCopy> Regions;
  Regions.reserve(Depth * Height);
  for (size_t S = 0; S < Depth; ++S)
    for (size_t R = 0; R < Height; ++R) {
      VkBufferCopy Reg{};
      Reg.srcOffset = 0;
      Reg.dstOffset = DstOffset + S * SlicePitch + R * Pitch;
      Reg.size = Width;
      Regions.push_back(Reg);
    }
  vkCmdCopyBuffer(Cmd, Staging, DstBuf, static_cast<uint32_t>(Regions.size()),
                  Regions.data());
  i8EndCmdBuffer(Cmd);
  auto Ev = submitWithEvent(Cmd, {});
  Guard.handOver(Ev);
  Ev->Msg = "memFillAsync3D";
}

// ============================================================================
// launchImpl
// ============================================================================

std::shared_ptr<chipstar::Event>
CHIPQueueVulkan::launchImpl(chipstar::ExecItem *ExecItem) {
  auto CmdLock = lockCmdRecord();
  if (!ExecItem)
    CHIPERR_LOG_AND_THROW("CHIPQueueVulkan::launchImpl received null ExecItem",
                          hipErrorInvalidValue);

  auto *VkExecItem = static_cast<CHIPExecItemVulkan *>(ExecItem);
  auto *Kernel =
      static_cast<CHIPKernelVulkan *>(VkExecItem->getVulkanKernel());
  if (!Kernel)
    CHIPERR_LOG_AND_THROW(
        "CHIPQueueVulkan::launchImpl: ExecItem has no kernel bound",
        hipErrorInvalidValue);

  auto *Module = Kernel->getVulkanModule();
  if (!Module)
    CHIPERR_LOG_AND_THROW(
        "CHIPQueueVulkan::launchImpl: kernel has no parent module",
        hipErrorInvalidValue);

  const std::string KernelName = Kernel->getName();
  const VulkanKernelReflection *Refl = Module->getReflection(KernelName);
  if (!Refl)
    CHIPERR_LOG_AND_THROW(
        "CHIPQueueVulkan::launchImpl: no reflection record for kernel",
        hipErrorInvalidValue);
  if (Refl->PhysicalPointers)
    static_cast<CHIPDeviceVulkan *>(ChipDevice_)->syncHostRanges();

  dim3 Grid = VkExecItem->getGrid();
  dim3 Block = VkExecItem->getBlock();
  VkPipeline Pipeline = Module->getOrCreatePipeline(
      KernelName, Block, VkExecItem->getSharedMem());
  VkDescriptorSetLayout DSLayout =
      Module->getOrCreateDescriptorSetLayout(KernelName);
  VkPipelineLayout PLLayout = Module->getOrCreatePipelineLayout(KernelName);
  if (Pipeline == VK_NULL_HANDLE || PLLayout == VK_NULL_HANDLE)
    CHIPERR_LOG_AND_THROW(
        "CHIPQueueVulkan::launchImpl: failed to build pipeline / layout",
        hipErrorInvalidValue);

  VkDevice Device = ChipDevice_->getLogicalDevice();

  const uint64_t BlockThreads = uint64_t(Block.x) * Block.y * Block.z;
  // Blocks per submit; the whole grid for a kernel that cannot tell.
  uint64_t SliceBlocks = uint64_t(Grid.x) * Grid.y * Grid.z;
  if (Refl->SliceOffset >= 0) {
    uint64_t Threads = Kernel->getSliceThreads();
    if (Refl->LocalMemBytes > 0)
      Threads = std::min<uint64_t>(
          Threads,
          std::min<uint64_t>(
              ChipVulkanLocalMemSubmitBytes,
              ChipDevice_->getProperties().limits.maxStorageBufferRange) /
              Refl->LocalMemBytes);
    SliceBlocks = std::max<uint64_t>(1, Threads / BlockThreads);
  }

  // Private arrays moved out of the kernel: one slice of the buffer per
  // invocation of a submit.
  if (Refl->LocalMemBytes > 0) {
    const uint64_t Threads =
        std::min(SliceBlocks, uint64_t(Grid.x) * Grid.y * Grid.z) *
        BlockThreads;
    const uint64_t Cap =
        ChipDevice_->getProperties().limits.maxStorageBufferRange;
    if (Threads > Cap / Refl->LocalMemBytes) {
      logError("kernel {}: its private arrays need {} bytes for {} threads "
               "({} bytes each), more than the {} byte storage buffer limit; "
               "launch with smaller blocks",
               KernelName, Threads * Refl->LocalMemBytes, Threads,
               Refl->LocalMemBytes, Cap);
      CHIPERR_LOG_AND_THROW("kernel private arrays exceed the device's "
                            "storage buffer limit",
                            hipErrorOutOfMemory);
    }
    const VkDeviceSize Need = Threads * Refl->LocalMemBytes;
    if (LocalMem_.Size < Need) {
      VkBufferCreateInfo BufInfo{};
      BufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      BufInfo.size = Need;
      BufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
      BufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      VmaAllocationCreateInfo AI{};
      AI.usage = VMA_MEMORY_USAGE_GPU_ONLY;
      AI.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
      LocalMemBuffer New;
      New.Size = Need;
      if (vmaCreateBuffer(ChipDevice_->getAllocator(), &BufInfo, &AI,
                          &New.Buffer, &New.Allocation,
                          nullptr) != VK_SUCCESS) {
        logError("kernel {}: allocating {} bytes for its private arrays "
                 "failed",
                 KernelName, Need);
        CHIPERR_LOG_AND_THROW("kernel private arrays: allocation failed",
                              hipErrorOutOfMemory);
      }
      if (LocalMem_.Buffer != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> Lock(QueueOpMtx_);
        RetiredLocalMem_.emplace_back(LocalMem_, TimelineValue_);
      }
      LocalMem_ = New;
    }
    // Free replaced buffers whose launches finished.
    uint64_t Done = 0;
    vkGetSemaphoreCounterValue(Device, TimelineSemaphore_, &Done);
    for (size_t I = 0; I < RetiredLocalMem_.size();) {
      if (RetiredLocalMem_[I].second <= Done) {
        vmaDestroyBuffer(ChipDevice_->getAllocator(),
                         RetiredLocalMem_[I].first.Buffer,
                         RetiredLocalMem_[I].first.Allocation);
        RetiredLocalMem_.erase(RetiredLocalMem_.begin() + I);
      } else
        ++I;
    }
  }

  auto NextDescPool = [&] {
    uint64_t Done = 0;
    vkGetSemaphoreCounterValue(Device, TimelineSemaphore_, &Done);
    auto Idle = std::find_if(
        RetiredDescPools_.begin(), RetiredDescPools_.end(),
        [&](const auto &Pool) { return Pool.second <= Done; });
    if (Idle != RetiredDescPools_.end()) {
      DescPool_ = Idle->first;
      RetiredDescPools_.erase(Idle);
      vkResetDescriptorPool(Device, DescPool_, 0);
      return;
    }
    VkDescriptorPoolSize PoolSize{};
    PoolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    PoolSize.descriptorCount = 32 * 1024;
    VkDescriptorPoolCreateInfo PoolInfo{};
    PoolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    PoolInfo.maxSets = 1024;
    PoolInfo.poolSizeCount = 1;
    PoolInfo.pPoolSizes = &PoolSize;
    VkDescriptorPool NewPool = VK_NULL_HANDLE;
    checkVk(vkCreateDescriptorPool(Device, &PoolInfo, nullptr, &NewPool),
            "vkCreateDescriptorPool failed in launchImpl", hipErrorOutOfMemory);
    DescPool_ = NewPool;
  };
  if (DescPool_ == VK_NULL_HANDLE)
    NextDescPool();
  VkDescriptorSet DescSet = VK_NULL_HANDLE;
  {
    VkDescriptorSetAllocateInfo AllocInfo{};
    AllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    AllocInfo.descriptorPool = DescPool_;
    AllocInfo.descriptorSetCount = 1;
    AllocInfo.pSetLayouts = &DSLayout;
    VkResult R = vkAllocateDescriptorSets(Device, &AllocInfo, &DescSet);
    if (R == VK_ERROR_OUT_OF_POOL_MEMORY || R == VK_ERROR_FRAGMENTED_POOL) {
      // No wait: it would hold ApiMtx against a callback gating this work.
      uint64_t Target;
      {
        std::lock_guard<std::mutex> Lock(QueueOpMtx_);
        Target = TimelineValue_;
      }
      RetiredDescPools_.emplace_back(DescPool_, Target);
      DescPool_ = VK_NULL_HANDLE;
      NextDescPool();
      AllocInfo.descriptorPool = DescPool_;
      DescSet = VK_NULL_HANDLE;
      R = vkAllocateDescriptorSets(Device, &AllocInfo, &DescSet);
    }
    if (R != VK_SUCCESS || DescSet == VK_NULL_HANDLE)
      CHIPERR_LOG_AND_THROW("vkAllocateDescriptorSets failed in launchImpl",
                            hipErrorOutOfMemory);
  }

  const auto &Bindings = VkExecItem->getBufferBindings();
  const auto &Ranges = VkExecItem->getBufferRanges();
  if (Bindings.size() != Ranges.size())
    CHIPERR_LOG_AND_THROW(
        "CHIPQueueVulkan::launchImpl: BufferBindings/Ranges size mismatch",
        hipErrorInvalidValue);

  std::vector<VkDescriptorBufferInfo> BufInfos;
  std::vector<VkWriteDescriptorSet> Writes;
  BufInfos.reserve(Bindings.size() + 3); // + POD argument, local, lock buffers
  Writes.reserve(Bindings.size() + 3);
  for (uint32_t I = 0; I < Bindings.size(); ++I) {
    VkBuffer Buf = Bindings[I];
    if (Buf == VK_NULL_HANDLE)
      continue; // A binding no argument uses.
    VkDescriptorBufferInfo &BI = BufInfos.emplace_back();
    BI.buffer = Buf;
    BI.offset = 0;
    BI.range = Ranges[I] == 0 ? VK_WHOLE_SIZE : Ranges[I];

    VkWriteDescriptorSet &W = Writes.emplace_back();
    W = {};
    W.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    W.dstSet = DescSet;
    W.dstBinding = I;
    W.dstArrayElement = 0;
    W.descriptorCount = 1;
    W.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    W.pBufferInfo = &BI;
  }
  if (Refl->LocalMemBytes > 0) {
    VkDescriptorBufferInfo &BI = BufInfos.emplace_back();
    BI = {LocalMem_.Buffer, 0, LocalMem_.Size};
    VkWriteDescriptorSet &W = Writes.emplace_back();
    W = {};
    W.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    W.dstSet = DescSet;
    W.dstBinding = static_cast<uint32_t>(Refl->LocalMemBinding);
    W.descriptorCount = 1;
    W.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    W.pBufferInfo = &BI;
  }
  std::vector<uint8_t> PCBlob = VkExecItem->getPushConstantBlob();
  // A pointer loaded from memory reaches the buffer by its address.
  if (Refl->LocalMemBytes > 0)
    for (const auto &Buf : Refl->Buffers)
      if (Buf.LocalMem && Buf.HasAddr && Buf.PCOffset >= 0 &&
          Buf.PCOffset + 16 <= static_cast<int32_t>(PCBlob.size())) {
        VkBufferDeviceAddressInfo Bdai{};
        Bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        Bdai.buffer = LocalMem_.Buffer;
        VkDeviceAddress Addr = vkGetBufferDeviceAddress(Device, &Bdai);
        std::memcpy(PCBlob.data() + Buf.PCOffset + 8, &Addr, sizeof(Addr));
      }
  VkBuffer PodBuf = VK_NULL_HANDLE;
  if (Refl->PodBufferBinding >= 0) {
    auto *Ctx = static_cast<CHIPContextVulkan *>(ChipDevice_->getContext());
    if (const auto *E = Ctx->getDevPtrEntry(Ctx->getPodArgBuffer()))
      PodBuf = E->Buffer;
    if (PodBuf == VK_NULL_HANDLE ||
        PCBlob.size() > CHIPContextVulkan::PodArgBufferSize)
      CHIPERR_LOG_AND_THROW("CHIPQueueVulkan::launchImpl: kernel arguments "
                            "exceed the POD argument buffer",
                            hipErrorLaunchFailure);
    VkDescriptorBufferInfo &BI = BufInfos.emplace_back();
    BI = {PodBuf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet &W = Writes.emplace_back();
    W = {};
    W.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    W.dstSet = DescSet;
    W.dstBinding = static_cast<uint32_t>(Refl->PodBufferBinding);
    W.descriptorCount = 1;
    W.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    W.pBufferInfo = &BI;
  }
  if (Refl->LockBinding >= 0) {
    auto *Ctx = static_cast<CHIPContextVulkan *>(ChipDevice_->getContext());
    VkDescriptorBufferInfo &BI = BufInfos.emplace_back();
    BI = {Ctx->getAtomicLockBuffer(), 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet &W = Writes.emplace_back();
    W = {};
    W.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    W.dstSet = DescSet;
    W.dstBinding = static_cast<uint32_t>(Refl->LockBinding);
    W.descriptorCount = 1;
    W.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    W.pBufferInfo = &BI;
  }
  if (!Writes.empty())
    vkUpdateDescriptorSets(Device, static_cast<uint32_t>(Writes.size()),
                           Writes.data(), 0, nullptr);

  // Drivers reset the GPU when one submit runs for seconds, so a large grid
  // goes in several.
  dim3 Step = Grid;
  uint64_t ProbeValue = 0; // Timeline value of the slice being timed.
  // This launch's slices after the timed ones: the first one's timeline value
  // and submit time, and the blocks submitted up to each.
  uint64_t FirstValue = 0;
  std::vector<uint64_t> SliceEnd;
  std::chrono::steady_clock::time_point FirstTime;
  const bool Sliced = Refl->SliceOffset >= 0 && Grid.x && Grid.y && Grid.z;
  uint64_t Want = SliceBlocks; // Blocks per slice.
  uint64_t Floor = Kernel->getSliceFloor();
  // A kernel's first launch times a small slice, so that a slow kernel never
  // gets a long one. Other work in the queue would be timed with it.
  bool Calibrate = false, Retimed = false;
  std::chrono::steady_clock::time_point ProbeTime;
  uint64_t GoodWant = 0; // Blocks of the last timed slice before growing.
  double GoodSeconds = 0;
  // Not a grid of few slices: blocks that share out work at run time would do
  // all of it in the first one.
  if (Sliced && !Floor && !Refl->LocalMemBytes && !InCallbackThread &&
      uint64_t(Grid.x) * Grid.y * Grid.z * BlockThreads >=
          16 * ChipVulkanProbeThreads) {
    std::lock_guard<std::mutex> Lock(QueueOpMtx_);
    uint64_t Done = 0;
    vkGetSemaphoreCounterValue(Device, TimelineSemaphore_, &Done);
    Calibrate = Done >= TimelineValue_;
  }
  if (Calibrate)
    Want = std::max<uint64_t>(1, ChipVulkanProbeThreads / BlockThreads);
  if (!Floor)
    Floor = ChipVulkanMaxThreadsPerSubmit;
  std::shared_ptr<chipstar::Event> LaunchEvent;
  for (uint32_t Z = 0; Z < Grid.z; Z += Step.z)
    for (uint32_t Y = 0; Y < Grid.y; Y += Step.y)
      for (uint32_t X = 0; X < Grid.x; X += Step.x) {
        if (Calibrate && ProbeValue) {
          VkSemaphoreWaitInfo WI{};
          WI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
          WI.semaphoreCount = 1;
          WI.pSemaphores = &TimelineSemaphore_;
          WI.pValues = &ProbeValue;
          VkResult Res = vkWaitSemaphores(Device, &WI, 20'000'000);
          const bool Prompt = Res == VK_SUCCESS;
          // Only in x: a row's edge clips a slice of a 2D or 3D grid, and its
          // time would pass for a larger one's.
          const bool CanGrow =
              Grid.y == 1 && Grid.z == 1 &&
              4 * Want * BlockThreads <= ChipVulkanMaxThreadsPerSubmit;
          // A late first slice may have waited for other streams' work, so
          // it is waited for and the next one timed instead. A slice
          // that may grow, or has grown, is timed to its end under 0.5 s. A
          // running callback may need the API lock held here.
          for (unsigned I = 0;
               Res == VK_TIMEOUT && I < (!Retimed ? 200u : CanGrow || GoodWant ? 50u : 0u);
               ++I)
            Res = CallbackRunning ? VK_NOT_READY
                                  : vkWaitSemaphores(Device, &WI, 10'000'000);
          if (Res != VK_TIMEOUT && Res != VK_NOT_READY)
            checkVk(Res, "launchImpl: vkWaitSemaphores failed", hipErrorTbd);
          ProbeValue = 0;
          if (!Prompt && !Retimed && Res == VK_SUCCESS) {
            Retimed = true;
          } else {
            const std::chrono::duration<double> Ran =
                std::chrono::steady_clock::now() - ProbeTime;
            // Four times the blocks in under twice the time: the slice did
            // not fill the device, so its time says little about the rate.
            const bool Flat =
                Res == VK_SUCCESS &&
                (!GoodWant || Ran.count() < 2 * GoodSeconds);
            if (!Prompt && Flat && CanGrow) {
              GoodWant = Want;
              GoodSeconds = Ran.count();
              Want *= 4;
            } else {
              Calibrate = false;
              // Done in time: the usual size. Late: no slice larger than the
              // largest one that stayed flat.
              if (Prompt)
                Want = SliceBlocks;
              else if (GoodWant && !Flat)
                Want = GoodWant;
              if (!Prompt && Res != VK_NOT_READY)
                Floor = Want * BlockThreads;
              if (Res == VK_NOT_READY)
                Floor = 0; // Not timed; a later launch does it.
              if (Floor) {
                Kernel->setSliceFloor(Floor);
                Kernel->setSliceThreads(Want * BlockThreads);
              } else {
                Floor = ChipVulkanMaxThreadsPerSubmit;
              }
            }
          }
        }
        // A sixteenth of the grid per slice, of 0.1 to 0.5 s at the rate this
        // launch's slices finish: drivers block a submit when tens of them
        // are unfinished.
        uint64_t Done = 0;
        vkGetSemaphoreCounterValue(Device, TimelineSemaphore_, &Done);
        const uint64_t SlicesDone =
            FirstValue
                ? std::min<uint64_t>(SliceEnd.size(),
                                     Done - std::min(Done, FirstValue - 1))
                : 0;
        if (SlicesDone) {
          const std::chrono::duration<double> Ran =
              std::chrono::steady_clock::now() - FirstTime;
          const double Rate = SliceEnd[SlicesDone - 1] / Ran.count();
          const uint64_t GridBlocks = uint64_t(Grid.x) * Grid.y * Grid.z;
          Want = uint64_t(
              std::clamp<double>(GridBlocks / 16, Rate / 10, Rate / 2));
          Want =
              std::min(GridBlocks, std::max(Want, (Floor + BlockThreads - 1) /
                                                      BlockThreads));
          Kernel->setSliceThreads(Want * BlockThreads);
        }
        // A dimension's step changes only where the lower dimensions restart.
        if (Sliced) {
          Step.x = std::min<uint64_t>(Grid.x, Want);
          if (X == 0)
            Step.y = std::min<uint64_t>(
                Grid.y, std::max<uint64_t>(1, Want / Step.x));
          if (X == 0 && Y == 0)
            Step.z = std::min<uint64_t>(
                Grid.z,
                std::max<uint64_t>(1, Want / (uint64_t(Step.x) * Step.y)));
        }
        // Later slices take a new command buffer, not a wait for a free one.
        VkCommandBuffer Cmd =
            acquireCmdBuffer(/*NoWait=*/LaunchEvent != nullptr);
        if (Cmd == VK_NULL_HANDLE)
          CHIPERR_LOG_AND_THROW(
              "CHIPQueueVulkan::launchImpl: acquireCmdBuffer returned null",
              hipErrorTbd);

        VkCommandBufferBeginInfo BeginInfo{};
        BeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        BeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(Cmd, &BeginInfo) != VK_SUCCESS)
          CHIPERR_LOG_AND_THROW("vkBeginCommandBuffer failed in launchImpl",
                                hipErrorTbd);

        if (Refl->SliceOffset >= 0) {
          const uint32_t Slice[] = {X, Y, Z, Grid.x, Grid.y, Grid.z};
          std::memcpy(PCBlob.data() + Refl->SliceOffset, Slice, sizeof(Slice));
        }
        vkCmdBindPipeline(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, Pipeline);
        vkCmdBindDescriptorSets(Cmd, VK_PIPELINE_BIND_POINT_COMPUTE, PLLayout,
                                /*firstSet=*/0, 1, &DescSet,
                                /*dynamicOffsetCount=*/0, nullptr);

        if (PodBuf != VK_NULL_HANDLE && !PCBlob.empty()) {
          // All queues share one VkQueue, so the barriers order this update
          // after every earlier dispatch reading the buffer and before this
          // one.
          VkMemoryBarrier MB{};
          MB.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
          MB.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
          MB.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &MB, 0,
                               nullptr, 0, nullptr);
          vkCmdUpdateBuffer(Cmd, PodBuf, 0, PCBlob.size(), PCBlob.data());
          MB.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          MB.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &MB,
                               0, nullptr, 0, nullptr);
        } else if (Refl->PushConstantBlockSize > 0 && !PCBlob.empty()) {
          const uint32_t PCSize =
              std::min<uint32_t>(Refl->PushConstantBlockSize,
                                 static_cast<uint32_t>(PCBlob.size()));
          vkCmdPushConstants(Cmd, PLLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                             /*offset=*/0, PCSize, PCBlob.data());
        }

        vkCmdDispatch(Cmd, std::min(Step.x, Grid.x - X),
                      std::min(Step.y, Grid.y - Y),
                      std::min(Step.z, Grid.z - Z));

        // A fence or semaphore wait does not make device writes visible to the
        // host.
        VkMemoryBarrier HostMB{};
        HostMB.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        HostMB.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        HostMB.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(Cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &HostMB, 0,
                             nullptr, 0, nullptr);

        if (vkEndCommandBuffer(Cmd) != VK_SUCCESS)
          CHIPERR_LOG_AND_THROW("vkEndCommandBuffer failed in launchImpl",
                                hipErrorTbd);

        IsEmptyQueue_.store(false);

        std::vector<std::shared_ptr<chipstar::Event>> NoWaits;
        // Before the submit: the slice may be done when it returns.
        const auto SubmitTime = std::chrono::steady_clock::now();
        LaunchEvent = submitWithEvent(Cmd, NoWaits);
        const uint64_t Value =
            static_cast<CHIPEventVulkan *>(LaunchEvent.get())->getDoneValue();
        if (Calibrate && !ProbeValue) {
          ProbeValue = Value;
          ProbeTime = SubmitTime;
        }
        // The buffer of moved private arrays fits this slice size only.
        if (Sliced && !Calibrate && !Refl->LocalMemBytes) {
          if (!FirstValue) {
            FirstValue = Value;
            FirstTime = SubmitTime;
          }
          SliceEnd.push_back((SliceEnd.empty() ? 0 : SliceEnd.back()) +
                             uint64_t(std::min(Step.x, Grid.x - X)) *
                                 std::min(Step.y, Grid.y - Y) *
                                 std::min(Step.z, Grid.z - Z));
        }
      }
  // The grid ended before the second timing: slow, or later launches wait too.
  if (Calibrate && Retimed) {
    if (GoodWant)
      Want = GoodWant;
    Kernel->setSliceFloor(Want * BlockThreads);
    Kernel->setSliceThreads(Want * BlockThreads);
  }
  // After the submit, so that a drain that sees it waits for this launch.
  // Only a kernel that binds the buffer can print or abort.
  if (std::any_of(Refl->Buffers.begin(), Refl->Buffers.end(), [](auto &B) {
        return B.DevGlobalName == "__hipspv_printf_buf";
      }))
    Module->PrintfPending = true;
  if (LaunchEvent)
    LaunchEvent->Msg = "KernelLaunch";
  return LaunchEvent;
}

std::vector<chipstar::DeviceVar *> CHIPDeviceVulkan::getDevicePrintfBuffers() {
  std::vector<chipstar::DeviceVar *> Out;
  // An uninitialized buffer holds whatever its allocation held before.
  for (auto *Mod : getCompiledModules()) {
    if (!static_cast<CHIPModuleVulkan *>(Mod)->PrintfPending.exchange(false))
      continue;
    for (auto *V : Mod->getDeviceVariables())
      if (Mod->deviceVariablesInitialized() &&
          V->getName() == "__hipspv_printf_buf" && V->getDevAddr())
        Out.push_back(V);
  }
  return Out;
}

// Format one record written by HIPSPVLowerToHLSLShape's device printf:
// [nwords, fmt_bytes | stderr<<31, fmt words, {tag, lo, hi}...].
static void printDevicePrintfRecord(const uint32_t *W, uint32_t NW) {
  uint32_t FmtBytes = W[1] & 0x7fffffffu;
  size_t FmtWords = (FmtBytes + 3) / 4;
  if (2 + FmtWords > NW)
    return;
  std::string Fmt(reinterpret_cast<const char *>(&W[2]), FmtBytes);
  struct Arg {
    uint32_t Tag;
    uint64_t V;
    std::string S;
  };
  std::vector<Arg> Args;
  for (size_t I = 2 + FmtWords; I + 3 <= NW;) {
    Arg A{W[I], W[I + 1] | (uint64_t(W[I + 2]) << 32), {}};
    I += 3;
    if (A.Tag == 4) {
      // The high word, when set, is the padded word count of a string
      // chosen at run time among several literals.
      size_t Bytes = A.V & 0xffffffffu,
             Words = (A.V >> 32) ? (A.V >> 32) : (Bytes + 3) / 4;
      if (I + Words > NW)
        break;
      A.S.assign(reinterpret_cast<const char *>(&W[I]), Bytes);
      I += Words;
    }
    Args.push_back(std::move(A));
  }
  std::string Out;
  size_t AI = 0;
  for (size_t P = 0; P < Fmt.size();) {
    if (Fmt[P] != '%') {
      Out += Fmt[P++];
      continue;
    }
    size_t Q = P + 1;
    if (Q < Fmt.size() && Fmt[Q] == '%') {
      Out += '%';
      P = Q + 1;
      continue;
    }
    std::string Spec = "%";
    for (; Q < Fmt.size() && strchr("-+ #0123456789.*", Fmt[Q]); ++Q)
      Spec += Fmt[Q] != '*' ? std::string(1, Fmt[Q])
              : AI < Args.size() ? std::to_string(int(Args[AI++].V)) : "0";
    while (Q < Fmt.size() && strchr("hlLqjzt", Fmt[Q]))
      ++Q;
    if (Q >= Fmt.size())
      break;
    char Conv = Fmt[Q];
    P = Q + 1;
    if (AI >= Args.size())
      continue;
    const Arg &A = Args[AI++];
    char Buf[512] = {0};
    uint64_t U = A.Tag == 1 ? uint64_t(uint32_t(A.V)) : A.V;
    double D;
    std::memcpy(&D, &A.V, sizeof(D));
    switch (Conv) {
    case 'd':
    case 'i':
      snprintf(Buf, sizeof(Buf), (Spec + "lld").c_str(), (long long)A.V);
      break;
    case 'u':
    case 'x':
    case 'X':
    case 'o':
      snprintf(Buf, sizeof(Buf), (Spec + "ll" + Conv).c_str(),
               (unsigned long long)U);
      break;
    case 'c':
      snprintf(Buf, sizeof(Buf), (Spec + "c").c_str(), (int)A.V);
      break;
    case 's':
      snprintf(Buf, sizeof(Buf), (Spec + "s").c_str(), A.S.c_str());
      break;
    case 'p':
      // Tag 3: a buffer pointer, whose address the device cannot record.
      snprintf(Buf, sizeof(Buf), A.Tag == 3 ? "(unknown)" : "0x%llx",
               (unsigned long long)A.V);
      break;
    default:
      if (Conv && strchr("fFeEgGaA", Conv))
        snprintf(Buf, sizeof(Buf), (Spec + Conv).c_str(), D);
      break;
    }
    Out += Buf;
  }
  fputs(Out.c_str(), (W[1] >> 31) ? stderr : stdout);
}

void CHIPQueueVulkan::drainDevicePrintf() {
  // A callback waiting for the queue would wait on itself.
  if (InDrain || InCallbackThread)
    return;
  auto *Dev = static_cast<CHIPDeviceVulkan *>(ChipDevice_);
  // Held from here, so that a second drain returns after the first has printed.
  std::lock_guard<std::mutex> PrintfLock(Dev->getPrintfMtx());
  auto Buffers = Dev->getDevicePrintfBuffers();
  if (Buffers.empty())
    return;
  struct Reset {
    CHIPDeviceVulkan *Dev;
    bool Done = false;
    ~Reset() {
      InDrain = false;
      // A failed drain leaves records in the buffers for the next one.
      if (!Done)
        for (auto *Mod : Dev->getCompiledModules())
          static_cast<CHIPModuleVulkan *>(Mod)->PrintfPending = true;
    }
  } ResetDrain{Dev};
  {
    // Kernels of every stream write the same buffers.
    std::lock_guard<std::mutex> SubmitLock(Dev->getSubmitMtx());
    checkVk(vkQueueWaitIdle(Dev->getComputeQueue()),
            "CHIPQueueVulkan::drainDevicePrintf: vkQueueWaitIdle failed",
            hipErrorTbd);
  }
  InDrain = true;
  bool Abort = false;
  for (auto *V : Buffers) {
    uint32_t Hdr[2] = {0, 0};
    memCopyAsyncImpl(Hdr, V->getDevAddr(), sizeof(Hdr),
                     hipMemcpyDeviceToHost);
    if (!Hdr[0] && !Hdr[1])
      continue;
    size_t Cap = V->getSize() / sizeof(uint32_t) - 3;
    size_t Used = std::min<size_t>(Hdr[0], Cap);
    std::vector<uint32_t> Data(Used);
    if (Used)
      memCopyAsyncImpl(Data.data(),
                       static_cast<char *>(V->getDevAddr()) + sizeof(Hdr),
                       Used * sizeof(uint32_t), hipMemcpyDeviceToHost);
    // Clear first, so a failed clear cannot replay the records.
    Abort |= Hdr[1] != 0;
    static const uint32_t Zero[2] = {0, 0};
    auto Ev = memCopyAsyncImpl(V->getDevAddr(), Zero, sizeof(Zero),
                               hipMemcpyHostToDevice);
    if (auto *EvVk = static_cast<CHIPEventVulkan *>(Ev.get()))
      if (VkFence F = EvVk->getFence())
        vkWaitForFences(ChipDevice_->getLogicalDevice(), 1, &F, VK_TRUE,
                        UINT64_MAX);
    for (size_t I = 0; I < Used;) {
      uint32_t NW = Data[I];
      if (NW < 2 || I + NW > Used)
        break;
      printDevicePrintfRecord(&Data[I], NW);
      I += NW;
    }
  }
  ResetDrain.Done = true;
  fflush(stdout);
  fflush(stderr);
  if (Abort && !getenv("CHIP_HOST_IGNORES_DEVICE_ABORT"))
    abort();
}

void CHIPQueueVulkan::finish() {
  finishWithoutEventsMtx();
  drainDevicePrintf();
  IsEmptyQueue_.store(true);
}

void CHIPQueueVulkan::finishWithoutEventsMtx() {
  // Waits for this queue's submits and stream callbacks, unless called from a
  // callback, which would wait on itself.
  if (!InCallbackThread && TimelineSemaphore_ != VK_NULL_HANDLE) {
    uint64_t Target;
    {
      std::lock_guard<std::mutex> Lock(QueueOpMtx_);
      Target = TimelineValue_;
    }
    waitTimeline(Target);
  }
  IsEmptyQueue_.store(true);
}

void CHIPQueueVulkan::waitTimeline(uint64_t Target) {
  VkSemaphoreWaitInfo WI{};
  WI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  WI.semaphoreCount = 1;
  WI.pSemaphores = &TimelineSemaphore_;
  WI.pValues = &Target;
  // WORKAROUND(CHIP-SPV/chipStar#2524): NVIDIA's vkWaitSemaphores does not
  // return after device loss. Remove when the driver returns DEVICE_LOST.
  VkResult Res;
  while ((Res = vkWaitSemaphores(ChipDevice_->getLogicalDevice(), &WI,
                                 1'000'000'000)) == VK_TIMEOUT) {
    if (!retryFailedSignal())
      CHIPERR_LOG_AND_THROW("a stream callback's completion could not be "
                            "signalled",
                            hipErrorUnknown);
    std::lock_guard<std::mutex> Lock(ChipDevice_->getSubmitMtx());
    Res = vkQueueSubmit(ChipDevice_->getComputeQueue(), 0, nullptr,
                        VK_NULL_HANDLE);
    if (Res != VK_SUCCESS)
      break;
  }
  checkVk(Res, "CHIPQueueVulkan::finish: vkWaitSemaphores failed", hipErrorTbd);
}

void CHIPQueueVulkan::finishUnlockingApiMtx(
    std::unique_lock<std::mutex> &ApiLock) {
  if (InCallbackThread || TimelineSemaphore_ == VK_NULL_HANDLE) {
    finish();
    return;
  }
  uint64_t Target;
  {
    std::lock_guard<std::mutex> Lock(QueueOpMtx_);
    Target = TimelineValue_;
  }
  ApiLock.unlock();
  waitTimeline(Target);
  ApiLock.lock();
  bool Idle;
  {
    std::lock_guard<std::mutex> Lock(QueueOpMtx_);
    Idle = TimelineValue_ == Target;
  }
  drainDevicePrintf();
  // A callback may have submitted during the wait.
  if (Idle)
    IsEmptyQueue_.store(true);
}

uint64_t CHIPQueueVulkan::reserveTimelineValue() {
  std::lock_guard<std::mutex> Lock(QueueOpMtx_);
  return ++TimelineValue_;
}

bool CHIPQueueVulkan::signalTimelineValue(uint64_t Value) {
  std::lock_guard<std::mutex> Lock(QueueOpMtx_);
  VkSemaphoreSignalInfo SI{};
  SI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
  SI.semaphore = TimelineSemaphore_;
  SI.value = Value;
  VkResult Res = vkSignalSemaphore(ChipDevice_->getLogicalDevice(), &SI);
  if (Res == VK_SUCCESS)
    return true;
  // Not thrown: this runs on the event monitor thread.
  logError("CHIPQueueVulkan: vkSignalSemaphore failed (VkResult={})",
           static_cast<int>(Res));
  FailedSignal_ = std::max(FailedSignal_, Value);
  return false;
}

bool CHIPQueueVulkan::retryFailedSignal() {
  std::lock_guard<std::mutex> Lock(QueueOpMtx_);
  if (!FailedSignal_)
    return true;
  VkSemaphoreSignalInfo SI{};
  SI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
  SI.semaphore = TimelineSemaphore_;
  SI.value = FailedSignal_;
  if (vkSignalSemaphore(ChipDevice_->getLogicalDevice(), &SI) != VK_SUCCESS)
    return false;
  FailedSignal_ = 0;
  return true;
}

bool CHIPQueueVulkan::query() {
  if (TimelineSemaphore_ == VK_NULL_HANDLE)
    return true;
  uint64_t Current = 0;
  checkVk(vkGetSemaphoreCounterValue(ChipDevice_->getLogicalDevice(),
                                     TimelineSemaphore_, &Current),
          "CHIPQueueVulkan::query: vkGetSemaphoreCounterValue failed",
          hipErrorTbd);

  uint64_t Target;
  {
    std::lock_guard<std::mutex> Lock(QueueOpMtx_);
    Target = TimelineValue_;
  }
  return Current >= Target;
}

std::shared_ptr<chipstar::Event> CHIPQueueVulkan::enqueueBarrierImpl(
    const std::vector<std::shared_ptr<chipstar::Event>> &EventsToWaitFor) {
  auto CmdLock = lockCmdRecord();
  VkCommandBuffer Cb = acquireCmdBuffer();
  VkCommandBufferBeginInfo BI{};
  BI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  BI.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  checkVk(vkBeginCommandBuffer(Cb, &BI),
          "CHIPQueueVulkan::enqueueBarrierImpl: vkBeginCommandBuffer failed",
          hipErrorTbd);

  VkMemoryBarrier MemBar{};
  MemBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  MemBar.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  MemBar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(Cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       /*dependencyFlags=*/0, 1, &MemBar, 0, nullptr, 0,
                       nullptr);

  checkVk(vkEndCommandBuffer(Cb),
          "CHIPQueueVulkan::enqueueBarrierImpl: vkEndCommandBuffer failed",
          hipErrorTbd);

  auto Marker = submitWithEvent(Cb, EventsToWaitFor);
  // Keeps the awaited events alive until the marker completes.
  for (auto &E : EventsToWaitFor)
    if (E)
      Marker->addDependency(E);
  return Marker;
}

std::shared_ptr<chipstar::Event> CHIPQueueVulkan::enqueueMarkerImpl() {
  auto CmdLock = lockCmdRecord();
  VkCommandBuffer Cb = acquireCmdBuffer();
  VkCommandBufferBeginInfo BI{};
  BI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  BI.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  checkVk(vkBeginCommandBuffer(Cb, &BI),
          "CHIPQueueVulkan::enqueueMarkerImpl: vkBeginCommandBuffer failed",
          hipErrorTbd);
  checkVk(vkEndCommandBuffer(Cb),
          "CHIPQueueVulkan::enqueueMarkerImpl: vkEndCommandBuffer failed",
          hipErrorTbd);
  return submitWithEvent(Cb, {});
}

std::shared_ptr<chipstar::Event>
CHIPQueueVulkan::memPrefetchImpl(const void * /*Ptr*/, size_t /*Count*/,
                                 int /*DstDevId*/) {
  // Vulkan has no prefetch.
  return enqueueMarkerImpl();
}

hipError_t CHIPQueueVulkan::getBackendHandles(uintptr_t *NativeHandles,
                                              int *NumHandles) {
  // Backend name, VkInstance, VkPhysicalDevice, VkDevice, VkQueue.
  constexpr int VulkanNumHandles = 5;
  if (NumHandles) {
    *NumHandles = VulkanNumHandles;
    return hipSuccess;
  }

  if (NativeHandles == nullptr)
    return hipErrorInvalidValue;

  NativeHandles[0] = reinterpret_cast<uintptr_t>("vulkan");
  auto *BVk = static_cast<CHIPBackendVulkan *>(Backend);
  NativeHandles[1] = reinterpret_cast<uintptr_t>(BVk->getInstance());
  NativeHandles[2] =
      reinterpret_cast<uintptr_t>(ChipDevice_->getPhysicalDevice());
  NativeHandles[3] =
      reinterpret_cast<uintptr_t>(ChipDevice_->getLogicalDevice());
  NativeHandles[4] =
      reinterpret_cast<uintptr_t>(ChipDevice_->getComputeQueue());
  return hipSuccess;
}

VkCommandBuffer CHIPQueueVulkan::acquireCmdBuffer(bool NoWait) {
  VkCommandBuffer Cb;
  auto Dev = ChipDevice_->getLogicalDevice();
  // A callback cannot wait: the slot may be gated on its own DoneValue.
  bool Grow = InCallbackThread || NoWait;
  for (;;) {
    uint64_t Pending = 0;
    {
      std::lock_guard<std::mutex> Lock(QueueOpMtx_);
      uint64_t Cur = 0;
      if (RingSlotValue_[RingHead_] > 0 && TimelineSemaphore_ != VK_NULL_HANDLE)
        checkVk(vkGetSemaphoreCounterValue(Dev, TimelineSemaphore_, &Cur),
                "acquireCmdBuffer: vkGetSemaphoreCounterValue failed",
                hipErrorTbd);
      if (Cur < RingSlotValue_[RingHead_] &&
          TimelineSemaphore_ != VK_NULL_HANDLE) {
        // Resetting a command buffer that is still pending drops its commands.
        if (!Grow) {
          Pending = RingSlotValue_[RingHead_];
        } else {
          VkCommandBufferAllocateInfo CBAI{};
          CBAI.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
          CBAI.commandPool = CommandPool_;
          CBAI.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
          CBAI.commandBufferCount = 1;
          CmdBufferRing_.reserve(CmdBufferRing_.size() + 1);
          RingSlotValue_.reserve(RingSlotValue_.size() + 1);
          VkCommandBuffer New;
          checkVk(vkAllocateCommandBuffers(Dev, &CBAI, &New),
                  "vkAllocateCommandBuffers (ring growth) failed", hipErrorTbd);
          CmdBufferRing_.insert(CmdBufferRing_.begin() + RingHead_, New);
          RingSlotValue_.insert(RingSlotValue_.begin() + RingHead_, 0);
        }
      }
      if (!Pending) {
        Cb = CmdBufferRing_[RingHead_];
        RingHead_ = (RingHead_ + 1) % CmdBufferRing_.size();
        break;
      }
    }
    VkSemaphoreWaitInfo WI{};
    WI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    WI.semaphoreCount = 1;
    WI.pSemaphores = &TimelineSemaphore_;
    WI.pValues = &Pending;
    // A running callback may gate the slot and need the API lock held here.
    while (vkWaitSemaphores(Dev, &WI, 10'000'000) == VK_TIMEOUT &&
           !CallbackRunning)
      ;
    // A slot that is still busy after this is replaced, not waited for again.
    Grow = true;
  }
  if (Cb != VK_NULL_HANDLE) {
    (void)vkResetCommandBuffer(Cb, /*flags=*/0);
  }
  return Cb;
}

void CHIPQueueVulkan::noteSubmit(VkResult R, VkCommandBuffer Cb, uint64_t Val) {
  if (R != VK_SUCCESS && R != VK_ERROR_DEVICE_LOST)
    return;
  // A lost submit still counts as pending, so its fence and other resources
  // stay in use until waited on.
  if (R == VK_ERROR_DEVICE_LOST)
    (void)vkQueueWaitIdle(ChipDevice_->getComputeQueue());
  TimelineValue_ = Val;
  for (uint32_t I = 0; I < CmdBufferRing_.size(); ++I)
    if (CmdBufferRing_[I] == Cb) {
      RingSlotValue_[I] = Val;
      break;
    }
}

std::shared_ptr<chipstar::Event> CHIPQueueVulkan::submitWithEvent(
    VkCommandBuffer Buf,
    const std::vector<std::shared_ptr<chipstar::Event>> &EventsToWaitFor) {
  std::shared_ptr<chipstar::Event> SignalEvent = Backend->createEventShared(
      ChipContext_, chipstar::EventFlags(), "submitWithEvent");
  auto *SignalVk = static_cast<CHIPEventVulkan *>(SignalEvent.get());

  uint64_t SignalTimelineVal = 0;

  // Waiting on the previous submit's value also makes its writes visible;
  // WaitVals[0] is filled in under the lock and 0 is trivially satisfied.
  std::vector<VkSemaphore> WaitSems{TimelineSemaphore_};
  std::vector<uint64_t> WaitVals{0};
  // Legacy default stream semantics: the default stream waits for every
  // blocking stream, and a blocking stream waits for the default stream.
  // This thread's drain runs inside finish(), whose callers may hold
  // QueueAddRemoveMtx; its copies need no cross-stream ordering.
  if (getQueueFlags().isBlocking() && !InDrain) {
    std::lock_guard<std::mutex> QLock(ChipDevice_->QueueAddRemoveMtx);
    std::vector<chipstar::Queue *> Others;
    if (isDefaultLegacyQueue()) {
      for (auto *Q : ChipDevice_->getQueuesNoLock())
        if (Q != this && Q->getQueueFlags().isBlocking())
          Others.push_back(Q);
      // The calling thread's per-thread default stream, which is not listed.
      auto *PT = chipstar::Device::getLivePerThreadQueue();
      if (PT && PT->getDevice() == ChipDevice_)
        Others.push_back(PT);
    } else if (auto *Def = ChipDevice_->getLegacyDefaultQueue()) {
      if (Def != this)
        Others.push_back(Def);
    }
    for (auto *Q : Others) {
      auto *QV = static_cast<CHIPQueueVulkan *>(Q);
      uint64_t V;
      {
        std::lock_guard<std::mutex> Lock(QV->QueueOpMtx_);
        V = QV->TimelineValue_;
      }
      if (V > 0 && QV->TimelineSemaphore_ != VK_NULL_HANDLE) {
        WaitSems.push_back(QV->TimelineSemaphore_);
        WaitVals.push_back(V);
      }
    }
  }
  // A VkFence can only be waited on by the host; only an event with no
  // recorded timeline value needs that.
  for (auto &E : EventsToWaitFor) {
    auto *Ev = static_cast<CHIPEventVulkan *>(E.get());
    if (Ev && Ev->getFence() != VK_NULL_HANDLE &&
        Ev->getDoneSem() == VK_NULL_HANDLE) {
      VkFence Wf = Ev->getFence();
      (void)waitGated([&](uint64_t T) {
        return vkWaitForFences(ChipDevice_->getLogicalDevice(), 1, &Wf,
                               VK_TRUE, T);
      });
    }
  }
  std::vector<VkPipelineStageFlags> WaitStages(
      WaitSems.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);

  VkTimelineSemaphoreSubmitInfo TsSubmit{};
  TsSubmit.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  TsSubmit.waitSemaphoreValueCount = static_cast<uint32_t>(WaitVals.size());
  TsSubmit.pWaitSemaphoreValues = WaitVals.data();
  TsSubmit.signalSemaphoreValueCount = 1;
  TsSubmit.pSignalSemaphoreValues = &SignalTimelineVal;

  VkSubmitInfo Submit{};
  Submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  Submit.pNext = &TsSubmit;
  Submit.waitSemaphoreCount = static_cast<uint32_t>(WaitSems.size());
  Submit.pWaitSemaphores = WaitSems.data();
  Submit.pWaitDstStageMask = WaitStages.data();
  Submit.commandBufferCount = (Buf != VK_NULL_HANDLE) ? 1u : 0u;
  Submit.pCommandBuffers = (Buf != VK_NULL_HANDLE) ? &Buf : nullptr;
  Submit.signalSemaphoreCount = 1;
  Submit.pSignalSemaphores = &TimelineSemaphore_;

  VkFence SignalFence = SignalVk ? SignalVk->getFence() : VK_NULL_HANDLE;
  if (SignalFence == VK_NULL_HANDLE) {
    SignalFence = FinishFence_;
    (void)vkResetFences(ChipDevice_->getLogicalDevice(), 1, &SignalFence);
  }

  {
    std::lock_guard<std::mutex> Lock(QueueOpMtx_);
    WaitVals[0] = TimelineValue_;
    SignalTimelineVal = TimelineValue_ + 1;
    // vkQueueSubmit requires external synchronization of the VkQueue.
    std::lock_guard<std::mutex> SubmitLock(ChipDevice_->getSubmitMtx());
    // The submit waits for unfinished events of other queues, so that no host
    // thread waits for them with the API lock held. Under SubmitMtx an
    // unfinished event's queue cannot pass its destructor's vkQueueWaitIdle;
    // a finished event's queue, and with it the semaphore, may be gone.
    for (auto &E : EventsToWaitFor) {
      auto *Ev = static_cast<CHIPEventVulkan *>(E.get());
      if (!Ev || Ev->getDoneSem() == VK_NULL_HANDLE ||
          Ev->getDoneSem() == TimelineSemaphore_ ||
          Ev->getFence() == VK_NULL_HANDLE ||
          vkGetFenceStatus(ChipDevice_->getLogicalDevice(), Ev->getFence()) !=
              VK_NOT_READY)
        continue;
      size_t I = 1;
      while (I < WaitSems.size() && WaitSems[I] != Ev->getDoneSem())
        ++I;
      if (I == WaitSems.size()) {
        WaitSems.push_back(Ev->getDoneSem());
        WaitVals.push_back(Ev->getDoneValue());
      } else {
        WaitVals[I] = std::max(WaitVals[I], Ev->getDoneValue());
      }
    }
    WaitStages.resize(WaitSems.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    TsSubmit.waitSemaphoreValueCount = static_cast<uint32_t>(WaitVals.size());
    TsSubmit.pWaitSemaphoreValues = WaitVals.data();
    Submit.waitSemaphoreCount = static_cast<uint32_t>(WaitSems.size());
    Submit.pWaitSemaphores = WaitSems.data();
    Submit.pWaitDstStageMask = WaitStages.data();
    VkResult Res =
        vkQueueSubmit(ChipDevice_->getComputeQueue(), 1, &Submit, SignalFence);
    noteSubmit(Res, Buf, SignalTimelineVal);
    if (SignalVk)
      SignalVk->setDone(TimelineSemaphore_, SignalTimelineVal);
    checkVk(Res, "CHIPQueueVulkan::submitWithEvent: vkQueueSubmit failed",
            hipErrorTbd);
  }

  IsEmptyQueue_.store(false);
  if (SignalVk)
    SignalVk->setRecording();
  // The event monitor frees it once its fence signals. A drain's events free
  // themselves: its callers hold QueueAddRemoveMtx, which orders after EventsMtx.
  // Tracking can fail after a successful submit; that must not fail the call.
  if (!InDrain) {
    try {
      LOCK(Backend->EventsMtx);
      Backend->trackEvent(SignalEvent);
    } catch (const std::exception &E) {
      logError("CHIPQueueVulkan::submitWithEvent: event not tracked: {}",
               E.what());
    }
  }
  return SignalEvent;
}


// ============================================================================
// CHIPBackendVulkan
// ============================================================================

CHIPBackendVulkan::CHIPBackendVulkan() = default;

CHIPBackendVulkan::~CHIPBackendVulkan() {
  // Events still tracked go before ~Backend frees the contexts.
  {
    LOCK(EventsMtx);
    Events.clear();
  }
  if (DebugMessenger_ != VK_NULL_HANDLE && Instance_ != VK_NULL_HANDLE) {
    auto Destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(Instance_, "vkDestroyDebugUtilsMessengerEXT"));
    if (Destroy)
      Destroy(Instance_, DebugMessenger_, nullptr);
    DebugMessenger_ = VK_NULL_HANDLE;
  }
  if (Instance_ != VK_NULL_HANDLE) {
    vkDestroyInstance(Instance_, nullptr);
    Instance_ = VK_NULL_HANDLE;
  }
}

chipstar::ExecItem *CHIPBackendVulkan::createExecItem(dim3 GridDim,
                                                      dim3 BlockDim,
                                                      size_t SharedMem,
                                                      hipStream_t ChipQueue) {
  return new CHIPExecItemVulkan(GridDim, BlockDim, SharedMem, ChipQueue);
}

std::string CHIPBackendVulkan::getDefaultJitFlags() { return std::string(); }

// Negative: native handles are not supported.
int CHIPBackendVulkan::ReqNumHandles() { return -1; }

void CHIPBackendVulkan::initializeImpl() {
  logTrace("CHIPBackendVulkan Initialize");
  // The Vulkan instance is the one platform.
  if (ChipEnvVars.getPlatformIdx() != 0)
    CHIPERR_LOG_AND_THROW("CHIP_PLATFORM for the Vulkan backend must be 0",
                          hipErrorInitializationError);

  VkApplicationInfo App{};
  App.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  App.pApplicationName = "chipStar";
  App.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  App.pEngineName = "chipStar";
  App.engineVersion = VK_MAKE_VERSION(0, 1, 0);
  App.apiVersion = VK_API_VERSION_1_3;

  ValidationEnabled_ = false;
  DebugUtilsEnabled_ = false;

  std::vector<const char *> WantLayers;
  std::vector<const char *> WantExts;

  if (chipVkValidationRequested()) {
    // Without the layer installed, run unvalidated rather than fail.
    uint32_t LayerCount = 0;
    vkEnumerateInstanceLayerProperties(&LayerCount, nullptr);
    std::vector<VkLayerProperties> Layers(LayerCount);
    vkEnumerateInstanceLayerProperties(&LayerCount, Layers.data());
    if (vkPropertyListContains(Layers, &VkLayerProperties::layerName,
                                "VK_LAYER_KHRONOS_validation")) {
      WantLayers.push_back("VK_LAYER_KHRONOS_validation");
      ValidationEnabled_ = true;
    } else {
      logWarn("CHIP_VK_VALIDATION requested but VK_LAYER_KHRONOS_validation "
              "is not installed; running without validation.");
    }

    uint32_t ExtCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &ExtCount, nullptr);
    std::vector<VkExtensionProperties> Exts(ExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &ExtCount, Exts.data());
    if (vkPropertyListContains(Exts, &VkExtensionProperties::extensionName,
                               VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
      WantExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
      DebugUtilsEnabled_ = true;
    } else if (ValidationEnabled_) {
      logWarn("VK_EXT_debug_utils not present; validation layer messages "
              "will not be routed through the chipStar logger.");
    }
  }

  // In pNext, it also reports vkCreateInstance and vkDestroyInstance.
  VkDebugUtilsMessengerCreateInfoEXT BootMsgInfo{};
  if (DebugUtilsEnabled_) {
    BootMsgInfo.sType =
        VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    BootMsgInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    BootMsgInfo.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    BootMsgInfo.pfnUserCallback = chipVkDebugCallback;
  }

  VkInstanceCreateInfo InstInfo{};
  InstInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  InstInfo.pApplicationInfo = &App;
  InstInfo.enabledLayerCount = static_cast<uint32_t>(WantLayers.size());
  InstInfo.ppEnabledLayerNames =
      WantLayers.empty() ? nullptr : WantLayers.data();
  InstInfo.enabledExtensionCount = static_cast<uint32_t>(WantExts.size());
  InstInfo.ppEnabledExtensionNames =
      WantExts.empty() ? nullptr : WantExts.data();
  if (DebugUtilsEnabled_)
    InstInfo.pNext = &BootMsgInfo;

  VkResult R = vkCreateInstance(&InstInfo, nullptr, &Instance_);
  if (R != VK_SUCCESS) {
    CHIPERR_LOG_AND_THROW(std::string("vkCreateInstance failed: ") +
                              std::to_string(static_cast<int>(R)),
                          hipErrorInitializationError);
  }
  if (DebugUtilsEnabled_) {
    auto Create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(Instance_, "vkCreateDebugUtilsMessengerEXT"));
    if (Create) {
      R = Create(Instance_, &BootMsgInfo, nullptr, &DebugMessenger_);
      if (R != VK_SUCCESS) {
        logWarn("vkCreateDebugUtilsMessengerEXT failed: {}; continuing "
                "without persistent debug messenger.",
                static_cast<int>(R));
        DebugMessenger_ = VK_NULL_HANDLE;
      }
    }
  }

  uint32_t PhysCount = 0;
  R = vkEnumeratePhysicalDevices(Instance_, &PhysCount, nullptr);
  if (R != VK_SUCCESS || PhysCount == 0) {
    CHIPERR_LOG_AND_THROW("No Vulkan physical devices found",
                          hipErrorInitializationError);
  }
  std::vector<VkPhysicalDevice> Phys(PhysCount);
  vkEnumeratePhysicalDevices(Instance_, &PhysCount, Phys.data());

  // One context with one device.
  CHIPContextVulkan *Ctx = new CHIPContextVulkan();
  addContext(Ctx);

  int Accepted = 0;
#ifdef __APPLE__
  bool StopAtExit = true;
#else
  bool StopAtExit = false;
#endif
  for (uint32_t i = 0; i < PhysCount; ++i) {
    VkPhysicalDeviceProperties Props{};
    vkGetPhysicalDeviceProperties(Phys[i], &Props);

    if (Props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
        Props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        Props.deviceType != VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) {
      logTrace("Skipping non-GPU Vulkan device '{}'", Props.deviceName);
      continue;
    }
    if (Props.apiVersion < VK_API_VERSION_1_3) {
      logTrace("Skipping Vulkan device '{}' with API < 1.3",
               Props.deviceName);
      continue;
    }

    VkPhysicalDeviceShaderFloat16Int8Features F16I8{};
    F16I8.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    VkPhysicalDeviceVulkan12Features V12{};
    V12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    V12.pNext = &F16I8;
    VkPhysicalDeviceFeatures2 Feat2{};
    Feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    Feat2.pNext = &V12;
    vkGetPhysicalDeviceFeatures2(Phys[i], &Feat2);
    if (V12.shaderInt8 != VK_TRUE && F16I8.shaderInt8 != VK_TRUE) {
      logTrace("Skipping Vulkan device '{}' (no shaderInt8)",
               Props.deviceName);
      continue;
    }
    // HIP device pointers are buffer device addresses.
    if (V12.bufferDeviceAddress != VK_TRUE) {
      logTrace("Skipping Vulkan device '{}' (no bufferDeviceAddress)",
               Props.deviceName);
      continue;
    }

    // Kernels use subgroup operations.
    VkPhysicalDeviceSubgroupProperties SgProps{};
    SgProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 Props2{};
    Props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    Props2.pNext = &SgProps;
    vkGetPhysicalDeviceProperties2(Phys[i], &Props2);
    if (!(SgProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
      logTrace(
          "Skipping Vulkan device '{}' (no subgroup ops in compute stage)",
          Props.deviceName);
      continue;
    }

    logInfo("Vulkan device {}: '{}' (apiVersion {}.{}.{})", Accepted,
            Props.deviceName, VK_API_VERSION_MAJOR(Props.apiVersion),
            VK_API_VERSION_MINOR(Props.apiVersion),
            VK_API_VERSION_PATCH(Props.apiVersion));

    // Only the suitable device CHIP_DEVICE names is used, as HIP device 0.
    if (Accepted++ != ChipEnvVars.getDeviceIdx())
      continue;
    StopAtExit |= Props.vendorID == 0x10de;
    CHIPDeviceVulkan *Dev = CHIPDeviceVulkan::create(Ctx, Phys[i], 0);
    (void)Dev; // create() registers it with the context.
    break;
  }
  if (Accepted == 0) {
    CHIPERR_LOG_AND_THROW(
        "No Vulkan physical device meets the chipStar requirements "
        "(GPU, Vulkan 1.3, shaderInt8, bufferDeviceAddress, compute-stage "
        "subgroup ops)",
        hipErrorInitializationError);
  }
  if (Accepted <= ChipEnvVars.getDeviceIdx())
    CHIPERR_LOG_AND_THROW("Selected Vulkan device " +
                              std::to_string(ChipEnvVars.getDeviceIdx()) +
                              " is out of range",
                          hipErrorInitializationError);

  EventMonitor_ = ::Backend->createEventMonitor_();

  // WORKAROUND(CHIP-SPV/chipStar#3039, no public NVIDIA tracker): the library
  // destructor that stops the backend without embedded kernels runs too late:
  // after NVIDIA's exit handler unloads the driver, and on macOS after globals.
  if (StopAtExit && CHIPNumRegisteredFatBinaries == 0)
    std::atexit(CHIPUninitialize);
}

void CHIPBackendVulkan::initializeFromNative(const uintptr_t * /*NH*/,
                                              int /*NumHandles*/) {
  CHIPERR_LOG_AND_THROW(
      "CHIPBackendVulkan::initializeFromNative not supported",
      hipErrorNotSupported);
}

chipstar::Queue *
CHIPBackendVulkan::createCHIPQueue(chipstar::Device *ChipDev) {
  return new CHIPQueueVulkan(ChipDev, chipstar::QueueFlags(), /*Priority=*/0);
}

std::shared_ptr<chipstar::Event>
CHIPBackendVulkan::createEventShared(chipstar::Context *ChipCtx,
                                     chipstar::EventFlags Flags,
                                     std::string Msg) {
  auto Event = std::make_shared<CHIPEventVulkan>(ChipCtx, Flags);
  if (!Msg.empty())
    Event->Msg = std::move(Msg);
  return Event;
}

chipstar::Event *
CHIPBackendVulkan::createEvent(chipstar::Context *ChipCtx,
                               chipstar::EventFlags Flags) {
  auto *Event = new CHIPEventVulkan(ChipCtx, Flags);
  Event->setUserEvent(true);
  return Event;
}

chipstar::CallbackData *
CHIPBackendVulkan::createCallbackData(hipStreamCallback_t Callback,
                                      void *UserData,
                                      chipstar::Queue *ChipQ) {
  if (Callback == nullptr || ChipQ == nullptr)
    return nullptr;
  return new CHIPCallbackDataVulkan(Callback, UserData, ChipQ);
}

chipstar::EventMonitor *CHIPBackendVulkan::createEventMonitor_() {
  auto *Monitor = new EventMonitorVulkan();
  Monitor->start();
  return Monitor;
}

hipEvent_t CHIPBackendVulkan::getHipEvent(void * /*NativeEvent*/) {
  CHIPERR_LOG_AND_THROW(
      "CHIPBackendVulkan::getHipEvent: native event interop not implemented",
      hipErrorNotSupported);
}

void *CHIPBackendVulkan::getNativeEvent(hipEvent_t /*HipEvent*/) {
  CHIPERR_LOG_AND_THROW(
      "CHIPBackendVulkan::getNativeEvent: native event interop not implemented",
      hipErrorNotSupported);
}

