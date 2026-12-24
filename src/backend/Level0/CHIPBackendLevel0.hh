/*
 * Copyright (c) 2021-22 chipStar developers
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

#ifndef CHIP_BACKEND_LEVEL0_H
#define CHIP_BACKEND_LEVEL0_H

#define L0_DEFAULT_QUEUE_PRIORITY ZE_COMMAND_QUEUE_PRIORITY_NORMAL

#include "../../CHIPBackend.hh"
#include "ze_api.h"
#include "../src/common.hh"
#include "zeHipErrorConversion.hh"
#include <algorithm>
#include <atomic>
#include <map>

static thread_local ze_result_t
    zeStatus; // instantiated in CHIPBackendLevel0.cc

std::string resultToString(ze_result_t zeStatus);

// fw declares
class CHIPBackendLevel0;
class CHIPContextLevel0;
class CHIPDeviceLevel0;
class CHIPModuleLevel0;
class CHIPTextureLevel0;
class CHIPEventLevel0;
class CHIPQueueLevel0;
class LZCommandList;
class LZEventPool;
class CHIPExecItemLevel0;
class CHIPKernelLevel0;

class CHIPExecItemLevel0 : public chipstar::ExecItem {
  CHIPKernelLevel0 *ChipKernel_ = nullptr;
  // When true, ChipKernel_ is a per-exec-item clone (its own
  // ze_kernel_handle_t) owned by this exec item and destroyed on teardown.
  // HIP graph kernel nodes use this so that two nodes launching the same
  // kernel bind their arguments to independent handles instead of clobbering
  // one shared handle (issue #782).
  bool OwnsKernel_ = false;

  // Replace ChipKernel_ with an owned, independent clone (its own
  // ze_kernel_handle_t) so this exec item binds arguments to a private handle
  // (issue #782). Defined out-of-line because it uses CHIPKernelLevel0::clone.
  void takeOwnedKernelClone();

public:
  CHIPExecItemLevel0(const CHIPExecItemLevel0 &Other)
      : CHIPExecItemLevel0(Other.GridDim_, Other.BlockDim_, Other.SharedMem_,
                           Other.ChipQueue_) {
    ChipKernel_ = Other.ChipKernel_;
    this->ArgsSetup = Other.ArgsSetup;
    this->Args_ = Other.Args_;
  }

  CHIPExecItemLevel0(dim3 GirdDim, dim3 BlockDim, size_t SharedMem,
                     hipStream_t ChipQueue)
      : ExecItem(GirdDim, BlockDim, SharedMem, ChipQueue) {}

  // Defined out-of-line because deleting ChipKernel_ needs the complete
  // CHIPKernelLevel0 type, which is not defined until later in this header.
  virtual ~CHIPExecItemLevel0() override;

  virtual void setupAllArgs() override;
  virtual chipstar::ExecItem *clone() const override;
  virtual void useIndependentKernelHandle() override { takeOwnedKernelClone(); }

  void setKernel(chipstar::Kernel *Kernel) override;
  chipstar::Kernel *getKernel() override;
};

class CHIPEventLevel0 : public chipstar::Event {
public:
  using ActionFn = std::function<void()>;

private:
  /// Device timestamp gets ultimately stored here
  uint64_t Timestamp_ = 0;
  /// Since device counters can overflow resulting in a negative time between
  /// two events, we store host timestamp as well to correct for this
  uint64_t HostTimestamp_ = 0, DeviceTimestamp_ = 0;
  friend class CHIPEventLevel0;
  friend class CHIPQueueLevel0; // Allow access to SignalEnqueued_ field
  // The handler of event_pool and event
  ze_event_handle_t Event_;
  ze_event_pool_handle_t EventPoolHandle_;

  // Per-record "slots" (fixes #1258): each hipEventRecord re-record allocates a
  // fresh L0 event handle and retires the previous (pool, event) pair here,
  // kept alive until its signal completes, instead of zeEventHostReset-ing one
  // shared handle that may still be referenced by in-flight barriers from a
  // circular stream-wait dependency (that reset SEGVs inside the L0 driver).
  std::vector<std::pair<ze_event_pool_handle_t, ze_event_handle_t>> RetiredSlots_;

  std::vector<ActionFn> Actions_;

public:
  ze_event_handle_t &get() { return Event_; }
  uint64_t &getTimestamp() { return Timestamp_; }
  uint64_t &getDeviceTimestamp() { return DeviceTimestamp_; }
  uint64_t &getHostTimestamp() { return HostTimestamp_; }
  uint32_t getValidTimestampBits();
  unsigned int EventPoolIndex;
  CHIPEventLevel0()
      : CHIPEventLevel0((CHIPContextLevel0 *)Backend->getActiveContext()) {}
  CHIPEventLevel0(CHIPContextLevel0 *ChipCtx,
                  chipstar::EventFlags Flags = chipstar::EventFlags());
  CHIPEventLevel0(CHIPContextLevel0 *ChipCtx, ze_event_handle_t NativeEvent);
  CHIPEventLevel0(CHIPContextLevel0 *ChipCtx, LZEventPool *EventPool,
                  unsigned int PoolIndex, chipstar::EventFlags Flags);
  virtual ~CHIPEventLevel0() override;

  virtual bool wait() override;

  virtual bool updateFinishStatus(bool ThrowErrorIfNotReady = true) override;

  unsigned long getFinishTime();

  virtual float getElapsedTime(chipstar::Event *Other) override;

  virtual void hostSignal() override;

  void reset();

  /// Re-record path (fixes #1258): retire the current L0 event handle (kept
  /// alive in RetiredSlots_) and swap in a fresh one instead of resetting the
  /// shared handle in place. Reaps already-completed retired slots. Used by
  /// CHIPQueueLevel0::recordEvent for hipEventRecord re-records.
  void reRecordReset();

  ze_event_handle_t &peek();

  /// Bind an action which is promised to be executed when the event is
  /// finished.
  void addAction(ActionFn Action) { Actions_.emplace_back(Action); }

  /// Execute the actions. The event must be finished.
  void doActions() {
    assert(isFinished() && "chipstar::Event must be finished first!");
    for (auto &Action : Actions_)
      Action();
    Actions_.clear();
  }

  void isDeletedSanityCheck() {
#ifndef NDEBUG
    chipstar::Event::isDeletedSanityCheck();

    if (!SignalEnqueued_ && DependsOnList.size() > 0) {
      // If this event has never been enqueued for signaling but has
      // dependencies, this might indicate a problem
      logWarn("Event {} (Msg: '{}') has dependencies but SignalEnqueued=false",
              (void *)this, Msg);
    }

    // Recursively check all dependencies for SignalEnqueued issues
    std::set<chipstar::Event *> visited;
    std::vector<chipstar::Event *> currentPath;

    std::function<void(chipstar::Event *)> validateDependencies =
        [&](chipstar::Event *event) {
          if (!event)
            return;

          // Check for circular dependency
          auto it = std::find(currentPath.begin(), currentPath.end(), event);
          if (it != currentPath.end()) {
            // Found circular dependency - print the entire chain
            std::string chainStr = "Circular dependency chain: ";
            for (auto pathIt = it; pathIt != currentPath.end(); ++pathIt) {
              chainStr += std::to_string((uintptr_t)*pathIt) + " ('" +
                          (*pathIt)->Msg + "')";
              if (pathIt + 1 != currentPath.end()) {
                chainStr += " -> ";
              }
            }
            chainStr += " -> " + std::to_string((uintptr_t)event) + " ('" +
                        event->Msg + "')";

            logError("Circular dependency detected: {}", chainStr);
          }

          if (visited.count(event))
            return;

          currentPath.push_back(event);
          visited.insert(event);

          // Check if this is a Level0 event and validate SignalEnqueued
          if (auto *eventLz = dynamic_cast<CHIPEventLevel0 *>(event)) {
            if (!eventLz->SignalEnqueued_ &&
                eventLz->EventStatus_ != EVENT_STATUS_INIT) {
              logError("Event {} (Msg: '{}') in dependency chain has "
                       "SignalEnqueued=false but is not in INIT state, "
                       "indicating use-after-reset",
                       (void *)eventLz, eventLz->Msg);
            }

            // Recursively check this event's dependencies
            for (auto &dep : eventLz->DependsOnList) {
              validateDependencies(dep.get());
            }
          }

          currentPath.pop_back();
        };

    // Start validation from this event
    validateDependencies(this);
#endif
  }
};

class CHIPCallbackDataLevel0 : public chipstar::CallbackData {
private:
  // ze_event_pool_handle_t ZeEventPool_;

public:
  std::mutex CallbackDataMtx;
  CHIPCallbackDataLevel0(hipStreamCallback_t CallbackF, void *CallbackArgs,
                         chipstar::Queue *ChipQueue);

  virtual ~CHIPCallbackDataLevel0() override {}
};

class CHIPEventMonitorLevel0 : public chipstar::EventMonitor {
  // variable for storing the how much time has passed since trying to exit
  // the monitor loop
  int TimeSinceStopRequested_ = 0;
  int LastPrint_ = 0;

  /**
   * @brief Check if stop was requested for this monitor, if so handle all
   * outstanding events
   */
  void checkExit();

  void checkCallbacks();

  void checkCmdLists();

public:
  ~CHIPEventMonitorLevel0() {
    logTrace("CHIPEventMonitorLevel0 DEST");
    join();
  };
  virtual void monitor() override;
};

class LZEventPool {
private:
  CHIPContextLevel0 *Ctx_;
  ze_event_pool_handle_t EventPool_;
  unsigned int Size_;
  unsigned int AllocatedCount_;
  std::stack<CHIPEventLevel0 *> Events_;

public:
  std::mutex EventPoolMtx;
  LZEventPool(CHIPContextLevel0 *Ctx, unsigned int Size);
  ~LZEventPool();
  bool EventAvailable() { return Events_.size() > 0; }
  ze_event_pool_handle_t &get() { return EventPool_; }

  void returnEvent(CHIPEventLevel0 *Event);

  std::shared_ptr<CHIPEventLevel0> getEvent();
};

class FencedCmdList {
  ze_command_list_handle_t ZeCmdList_ = nullptr;
  ze_fence_handle_t ZeFence_ = nullptr;
  ze_fence_desc_t ZeFenceDesc_ = {ZE_STRUCTURE_TYPE_FENCE_DESC, nullptr, 0};
  ze_command_queue_handle_t AssociatedQueue_ = nullptr;

public:
  FencedCmdList(ze_device_handle_t &DevLz, ze_context_handle_t &CtxLz,
                ze_command_list_desc_t &Desc) {
    zeStatus = zeCommandListCreate(CtxLz, DevLz, &Desc, &ZeCmdList_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to create command list");
  }

  void wait() {
    zeStatus = zeFenceHostSynchronize(ZeFence_, UINT64_MAX);
    CHIPERR_CHECK_LOG_AND_THROW_TABLE(zeFenceHostSynchronize);
  }

  bool reset() {
    zeStatus = zeFenceReset(ZeFence_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to reset fence");
    zeStatus = zeCommandListReset(ZeCmdList_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to reset command list");
    return true;
  }

  void execute(ze_command_queue_handle_t &CmdQLz) {
    AssociatedQueue_ = CmdQLz;
    zeStatus = zeFenceCreate(CmdQLz, &ZeFenceDesc_, &ZeFence_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to create fence");
    zeStatus = zeCommandListClose(ZeCmdList_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to close command list");

    zeStatus =
        zeCommandQueueExecuteCommandLists(CmdQLz, 1, &ZeCmdList_, ZeFence_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to execute command list");
  }

  bool isFinished() {
    zeStatus = zeFenceQueryStatus(ZeFence_);
    return zeStatus == ZE_RESULT_SUCCESS;
  }

  /**
   * @brief Destroy the fence if it exists. Per Level Zero spec, fences must
   * be destroyed before their associated command queue. This method allows
   * explicit fence destruction when a queue is being destroyed.
   */
  void destroyFence() {
    if (ZeFence_) {
      zeStatus = zeFenceDestroy(ZeFence_);
      CHIPERR_CHECK_LOG_AND_ABORT("Failed to destroy fence");
      ZeFence_ = nullptr;
      AssociatedQueue_ = nullptr;
    }
  }

  ~FencedCmdList() {
    zeStatus = zeCommandListDestroy(ZeCmdList_);
    CHIPERR_CHECK_LOG_AND_ABORT("Failed to destroy command list");

    if (ZeFence_) {
      zeStatus = zeFenceDestroy(ZeFence_);
      CHIPERR_CHECK_LOG_AND_ABORT("Failed to destroy fence");
    }
  }

  ze_command_list_handle_t &getCmdList() { return ZeCmdList_; }
  ze_fence_handle_t &getFence() { return ZeFence_; }
  ze_command_queue_handle_t getAssociatedQueue() const { return AssociatedQueue_; }
};

class CHIPQueueLevel0 : public chipstar::Queue {
protected:
  ze_context_handle_t ZeCtx_;
  ze_device_handle_t ZeDev_;
  CHIPDeviceLevel0 *ChipDevLz_;
  CHIPContextLevel0 *ChipCtxLz_;
  ze_fence_handle_t ZeFenceLast_ = nullptr;

  // The shared memory buffer
  void *SharedBuf_;
  
  // Lazy-allocated pattern buffer for 3D memset operations
  void *PatternBuffer3D_;
  static constexpr size_t PATTERN_BUFFER_SIZE = 4096; // 4KB pattern buffer
  
  // Ensure pattern buffer is allocated (lazy initialization)
  void ensurePatternBufferAllocated();

  virtual bool query() override;

  // Marker query() keeps on the command list, which other streams may share.
  ze_event_pool_handle_t QueryEventPool_ = nullptr;
  ze_event_handle_t QueryEvent_ = nullptr;
  bool QueryArmed_ = false;
  uint64_t QuerySubmitCount_ = 0;
  // The command list was handed to the application; SubmitCount_ cannot see its appends.
  std::atomic<bool> NativeHandlesSharedWithExternal_{false};

  // In case of interop queue may or may not be owned by chipStar
  // Ownership indicator helps during teardown
  bool zeCmdQOwnership_{true};
  /**
   * @brief Command queue handle
   * chipStar Uses the immediate command list for all its operations. However,
   * if you wish to call SYCL from HIP using the Level Zero backend then you
   * need pointers to the command queue as well. This is that command queue.
   * Current implementation does nothing with it.
   */
  ze_command_queue_group_properties_t QueueProperties_;
  ze_command_queue_desc_t QueueDescriptor_;
  ze_command_list_desc_t CommandListDesc_;

  ze_command_queue_group_properties_t QueuePropertiesCopy_;
  ze_command_queue_desc_t QueueDescriptorCopy_;
  ze_command_list_desc_t CommandListDescCopy_;

  ze_command_queue_handle_t ZeCmdQ_ = 0;
  ze_command_list_handle_t ZeCmdListImm_ = 0;
  ze_command_list_handle_t ZeCmdListImmCopy_ = 0;

  void initializeCmdListImm();

public:
  void recordEvent(chipstar::Event *ChipEvent) override;
  // Shared mutex for ZeCmdListImm_. On single-hardware-queue devices (e.g.
  // Intel Arc B570, numQueues=1), all HIP streams share one L0 immediate CL
  // handle, so they share this mutex. On multi-queue devices each stream gets
  // its own private mutex via make_shared in initializeCmdListImm().
  std::shared_ptr<std::mutex> CmdListMtx_;
  std::atomic<bool> IsEmptyQueue_{true};
  // Number of times work was submitted to this queue.
  std::atomic<uint64_t> SubmitCount_{0};
  // Callbacks on this stream not yet waited for by later work. Guarded by
  // CmdListMtx_, as is CallbackDeps_ (keeps waited-on events alive until finish).
  std::shared_ptr<chipstar::Event> PendingCallback_;
  std::vector<std::shared_ptr<chipstar::Event>> CallbackDeps_;
  // Caller holds CmdListMtx_; makes later work wait for a pending callback.
  void markBusy();
  // Caller holds CmdListMtx_.
  bool callbackPendingNoLock();
  void waitForCallbacks() override;
  // Tracks whether zeCommandListHostSynchronize has been called at least once
  // on this queue's command list(s). Intel Arc L0 driver requires one full
  // blocking sync to transition a command list to "idle" state that allows
  // subsequent kernels to execute in parallel across command lists.
  std::atomic<bool> CmdListInitialized_{false};
  /// Cross-queue sync marker events that must be kept alive until this queue
  /// is finished. Without this, checkEvents() may recycle their underlying
  /// ze_events while GPU operations on this queue still reference them.
  std::vector<std::shared_ptr<chipstar::Event>> PendingCrossQueueDeps_;

  bool sharesInOrderList(chipstar::Queue *Other) override {
    auto *O = static_cast<CHIPQueueLevel0 *>(Other);
    return O && O->ZeCmdListImm_ == ZeCmdListImm_ &&
           O->ZeCmdListImmCopy_ == ZeCmdListImmCopy_ &&
           ZeCmdListImmCopy_ == ZeCmdListImm_;
  }

  // this returns whether or not a queue is empty.
  // if the per-queue atomic tracking isEmpty is true, return
  // true since it is only true at initial state or after we've confirmed via L0 call.
  // if it is false, the queue may be busy or it may have finished
  // all work, so we check with a call to zeCommandListHostSynchronize(ZeCmdListImm_, 0).
  // because there is a possible race due to the gap between reading this value and returning
  // (a concurrent submitter could IsEmptyQueue_.store(false) between the L0 check
  // and a IsEmptyQueue_.store(true)
  // resulting in setting IsEmptyQueue_ true while there actually is work in the queue)
  // we use the command list lock (CmdListMtx_)
  // if we can't get the lock, someone is submitting, so return false.
  // if we get the lock, check if it's really busy with zeCommandListHostSynchronize.
  // if it's true (not busy), update IsEmptyQueue_ and return true. else, return false.
  bool isEmptyQueue() override {
    // The app may have appended work chipStar never saw; ask Level Zero.
    if (NativeHandlesSharedWithExternal_)
      return zeCommandListHostSynchronize(ZeCmdListImm_, 0) == ZE_RESULT_SUCCESS;
#ifdef CHIP_LZ_API_QUERY_QUEUE_EMPTY
    // Fast path: an idle queue (IsEmptyQueue_ == true) is definitively empty,
    // so return without a Level Zero round-trip. This keeps a null-stream launch
    // that scans N idle streams at O(1) per stream instead of O(N)
    // zeCommandListHostSynchronize() calls (see tests/benchmarks/manySmallKernels).
    if (IsEmptyQueue_.load(std::memory_order_relaxed))
      return true;
    std::unique_lock<std::mutex> Lk(*CmdListMtx_, std::try_to_lock);
    if (!Lk.owns_lock() || callbackPendingNoLock())
      return false;
    return (zeCommandListHostSynchronize(ZeCmdListImm_, 0) == ZE_RESULT_SUCCESS);
#else
    bool is_empty = IsEmptyQueue_.load(std::memory_order_relaxed);
    if (is_empty) return true;
    std::unique_lock<std::mutex> lock_guard(*CmdListMtx_, std::try_to_lock);
    if (!lock_guard.owns_lock()) {
      // Submitter holds the lock; conservatively say busy.
      return false;
    }
    // Re-check under lock (another thread may have just updated to true while waiting for the lock)
    if (callbackPendingNoLock()) return false;
    is_empty = IsEmptyQueue_.load(std::memory_order_relaxed);
    if (is_empty) return true;
    is_empty = (zeCommandListHostSynchronize(ZeCmdListImm_, 0) == ZE_RESULT_SUCCESS);
    if (is_empty) IsEmptyQueue_.store(true, std::memory_order_relaxed);
    return is_empty;
#endif
  }

  std::vector<ze_event_handle_t> getEventListHandles(
      const std::vector<std::shared_ptr<chipstar::Event>> &EventsToWaitFor);

  /**
   * @brief Get the Cmd List object, either immediate or regular
   *
   * @return ze_command_list_handle_t
   */
  ze_command_list_handle_t getCmdListImm();
  ze_command_list_handle_t getCmdListImmCopy();
  CHIPDeviceLevel0 *getDeviceLz() { return ChipDevLz_; }
  CHIPContextLevel0 *getContextLz() { return ChipCtxLz_; }
  
  // Helper function to create a marker event with its lock
  std::tuple<std::shared_ptr<chipstar::Event>, std::unique_lock<std::mutex>>
  createMarkerEventWithLock(CHIPContextLevel0* Ctx, const std::string& Name);
  
  std::pair<std::vector<ze_event_handle_t>, chipstar::LockGuardVector>
  addDependenciesQueueSync(std::shared_ptr<chipstar::Event> TargetEvent);

  size_t getMaxMemoryFillPatternSize() {
    return QueueProperties_.maxMemoryFillPatternSize;
  }
  CHIPQueueLevel0(CHIPDeviceLevel0 *ChipDev);
  CHIPQueueLevel0(CHIPDeviceLevel0 *ChipDev, chipstar::QueueFlags Flags);
  CHIPQueueLevel0(CHIPDeviceLevel0 *ChipDev, chipstar::QueueFlags Flags,
                  int Priority);
  CHIPQueueLevel0(CHIPDeviceLevel0 *ChipDev, ze_command_queue_handle_t ZeQue);
  virtual ~CHIPQueueLevel0() override;

  virtual void addCallback(hipStreamCallback_t Callback,
                           void *UserData) override;

  virtual std::shared_ptr<chipstar::Event>
  launchImpl(chipstar::ExecItem *ExecItem) override;

  virtual void finish() override;
  void finishNoLock(); // Helper that assumes EventsMtx is already held

  void storeCrossQueueDeps(
      std::vector<std::shared_ptr<chipstar::Event>> Markers) override {
    for (auto& M : Markers)
      PendingCrossQueueDeps_.push_back(std::move(M));
  }

  virtual std::shared_ptr<chipstar::Event>
  memCopyAsyncImpl(void *Dst, const void *Src, size_t Size,
                   hipMemcpyKind Kind) override;

  /*
   * @brief Execute a given FencedCmdList, move it to the backend tracker, and
   * update LastEvent
   *
   * @param CommandList a handle to the command list to execute
   * @param Event an optional event to update LastEvent
   */
  void executeCommandList(Borrowed<FencedCmdList> &CommandList,
                          std::shared_ptr<chipstar::Event> Event);

  /**
   * @brief Execute a given immediate command list (by doing nothing), and
   * update LastEvent
   *
   * @param CommandList a handle to the command list to execute
   * @param Event an optional event to update LastEvent
   */
  void executeCommandList(ze_command_list_handle_t &CommandList,
                          std::shared_ptr<chipstar::Event> Event);

  ze_command_queue_handle_t &getCmdQueue() { return ZeCmdQ_; }
  void *getSharedBufffer() { return SharedBuf_; };

  virtual std::shared_ptr<chipstar::Event>
  memFillAsyncImpl(void *Dst, size_t Size, const void *Pattern,
                   size_t PatternSize) override;

  virtual std::shared_ptr<chipstar::Event>
  memCopy2DAsyncImpl(void *Dst, size_t Dpitch, const void *Src, size_t Spitch,
                     size_t Width, size_t Height, hipMemcpyKind Kind) override;

  virtual std::shared_ptr<chipstar::Event>
  memCopy3DAsyncImpl(void *Dst, size_t Dpitch, size_t Dspitch, const void *Src,
                     size_t Spitch, size_t Sspitch, size_t Width, size_t Height,
                     size_t Depth, hipMemcpyKind Kind) override;

  virtual void memFillAsync3D(hipPitchedPtr PitchedDevPtr, int Value,
                              hipExtent Extent) override;

  virtual std::shared_ptr<chipstar::Event>
  memCopyToImage(ze_image_handle_t TexStorage, const void *Src,
                 const chipstar::RegionDesc &SrcRegion);

  virtual hipError_t getBackendHandles(uintptr_t *NativeInfo,
                                       int *NumHandles) override;

  virtual std::shared_ptr<chipstar::Event> enqueueMarkerImpl() override;

  virtual std::shared_ptr<chipstar::Event> enqueueBarrierImpl(
      const std::vector<std::shared_ptr<chipstar::Event>> &EventsToWaitFor)
      override;

  virtual std::shared_ptr<chipstar::Event>
  memPrefetchImpl(const void *Ptr, size_t Count, int DstDevId) override;

  void setCmdQueueOwnership(bool isOwnedByChip) {
    zeCmdQOwnership_ = isOwnedByChip;
  }
}; // end CHIPQueueLevel0

class CHIPContextLevel0 : public chipstar::Context {
  std::vector<LZEventPool *> EventPools_;
  size_t CmdListsRequested_ = 0;
  size_t CmdListsReused_ = 0;
  size_t EventsRequested_ = 0;
  size_t EventsReused_ = 0;
  size_t EventPoolSize_ = 10;
  std::mutex FencedCmdListsMtx_;
  std::stack<std::unique_ptr<FencedCmdList>> FencedCmdListsPool_;

public:
  /**
   * @brief Return a regular command list from a stack in this context, creating
   * one if none are available.
   *
   * @return Borrowed<FencedCmdList> a unique_ptr to FencedCmdList which will
   * return back to the pool upon destruction
   */
  Borrowed<FencedCmdList> getCmdListReg();

  /**
   * @brief Destroy all fences in the pool that are assocated with a given queue.
   * Per Level Zero spec, fences must be destroyed before the command queue.
   *
   * @param Queue The queue handle whose fences should be destroyed
   */
  void destroyFencesForQueue(ze_command_queue_handle_t Queue);

  /**
   * @brief Ger a shared_event from the pool, creating one if none are
   */
  std::shared_ptr<CHIPEventLevel0> getEventFromPool();

  /**
   * @brief Process finished events from Backend::Events, update their status,
   * release dependencies and return to event pool
   */
  void checkEvents() override;

  bool ownsZeContext = true;
  void setZeContextOwnership(bool keepOwnership) {
    ownsZeContext = keepOwnership;
  }
  ze_context_handle_t ZeCtx;
  ze_driver_handle_t ZeDriver;
  CHIPContextLevel0(ze_driver_handle_t ZeDriver, ze_context_handle_t &&ZeCtx)
      : ZeCtx(ZeCtx), ZeDriver(ZeDriver) {}
  CHIPContextLevel0(ze_driver_handle_t ZeDriver, ze_context_handle_t ZeCtx)
      : ZeCtx(ZeCtx), ZeDriver(ZeDriver) {}
  virtual ~CHIPContextLevel0() override;

  void *allocateImpl(
      size_t Size, size_t Alignment, hipMemoryType MemTy,
      chipstar::HostAllocFlags Flags = chipstar::HostAllocFlags()) override;

  void importHostMemory(void *HostPtr, size_t SizeBytes) override;
  void releaseHostMemory(void *HostPtr) override;
  
  bool isAllocatedPtrMappedToVM(void *Ptr) override { return false; } // TODO
  void freeImpl(void *Ptr) override;
  ze_context_handle_t &get() { return ZeCtx; }

}; // CHIPContextLevel0

class CHIPModuleLevel0 : public chipstar::Module {
  ze_module_handle_t ZeModule_ = nullptr;
  // Device library modules created during fallback linking.
  // These must remain alive after zeModuleDynamicLink.
  std::vector<ze_module_handle_t> LinkedDeviceLibModules_;

public:
  CHIPModuleLevel0(const SPVModule &Src) : Module(Src) {}

  virtual ~CHIPModuleLevel0() {
    logTrace("destroy CHIPModuleLevel0 {}", (void *)this);
    for (auto *K : ChipKernels_) // Kernels must be destroyed before the module.
      delete K;
    ChipKernels_.clear();
    if (ZeModule_) {
      // The application must not call this function from
      // simultaneous threads with the same module handle.
      // Done via destructor should not be called from multiple threads
      auto Result = zeModuleDestroy(ZeModule_);
      assert(Result == ZE_RESULT_SUCCESS && "Double free?");
    }
    // Destroy device library modules after main module.
    // After zeModuleDynamicLink, all modules are linked together.
    // Destroying the main module should handle cleanup, but we destroy
    // device library modules explicitly to be safe.
    for (auto LibModule : LinkedDeviceLibModules_) {
      if (LibModule) {
        zeModuleDestroy(LibModule);
      }
    }
    LinkedDeviceLibModules_.clear();
  }

  /**
   * @brief Compile this module.
   * Extracts kernels, sets the ze_module
   *
   * @param chip_dev device for which to compile this module for
   */
  virtual void compile(chipstar::Device *ChipDev) override;
  /**
   * @brief return the raw module handle
   *
   * @return ze_module_handle_t
   */
  ze_module_handle_t &get() { return ZeModule_; }
};

class CHIPKernelLevel0 : public chipstar::Kernel {
protected:
  ze_kernel_handle_t ZeKernel_;
  size_t MaxDynamicLocalSize_;
  size_t MaxWorkGroupSize_;
  size_t StaticLocalSize_;
  size_t PrivateSize_;

  CHIPModuleLevel0 *Module;
  CHIPDeviceLevel0 *Device;

public:
  // Tracks whether zeKernelSetIndirectAccess has already been called on
  // this kernel handle. The L0 driver appears to serialize this call
  // globally; calling it once per kernel instead of once per launch
  // avoids contention/deadlocks with high launch rates.
  std::atomic<bool> IndirectAccessSet_{false};

  CHIPKernelLevel0();

  virtual ~CHIPKernelLevel0() {
    logTrace("destroy CHIPKernelLevel0 {}", (void *)this);
    // The application must not call this function from
    // simultaneous threads with the same kernel handle.
    // Done via destructor should not be called from multiple threads
    auto Result = zeKernelDestroy(ZeKernel_);
    assert(Result == ZE_RESULT_SUCCESS && "Double free?");
  }

  CHIPKernelLevel0(ze_kernel_handle_t ZeKernel, CHIPDeviceLevel0 *Dev,
                   std::string FuncName, SPVFuncInfo *FuncInfo,
                   CHIPModuleLevel0 *Parent);
  ze_kernel_handle_t &get();

  /// Create an independent copy of this kernel with its own
  /// ze_kernel_handle_t (a fresh handle from the parent module, as Level Zero
  /// has no zeKernelClone) so that argument bindings on the clone do not affect
  /// this kernel's handle. The caller owns the returned object and must delete
  /// it. Used by HIP graph kernel nodes (issue #782).
  CHIPKernelLevel0 *clone();

  CHIPModuleLevel0 *getModule() override { return Module; }
  const CHIPModuleLevel0 *getModule() const override { return Module; }
  virtual hipError_t getAttributes(hipFuncAttributes *Attr) override;
};

// The struct that accomodate the L0/Hip texture object's content
class CHIPTextureLevel0 : public chipstar::Texture {
  ze_image_handle_t Image;
  ze_sampler_handle_t Sampler;

public:
  CHIPTextureLevel0(const hipResourceDesc &ResDesc, ze_image_handle_t TheImage,
                    ze_sampler_handle_t TheSampler)
      : chipstar::Texture(ResDesc), Image(TheImage), Sampler(TheSampler) {}

  // Destructors are implicitly noexcept: an escaping exception during stack
  // unwinding would call std::terminate. Skip null handles and never let a
  // failure propagate out of the destructor (log instead of throw). See #1256.
  virtual ~CHIPTextureLevel0() {
    if (Image) {
      zeStatus = zeImageDestroy(Image);
      if (zeStatus != ZE_RESULT_SUCCESS)
        logError("zeImageDestroy failed in ~CHIPTextureLevel0: {}", zeStatus);
    }
    if (Sampler) {
      zeStatus = zeSamplerDestroy(Sampler);
      if (zeStatus != ZE_RESULT_SUCCESS)
        logError("zeSamplerDestroy failed in ~CHIPTextureLevel0: {}", zeStatus);
    }
  }

  ze_image_handle_t getImage() const { return Image; }
  ze_sampler_handle_t getSampler() const { return Sampler; }
};

class CHIPDeviceLevel0 : public chipstar::Device {
  ze_device_handle_t ZeDev_;
  ze_context_handle_t ZeCtx_;

  ze_command_queue_group_properties_t CopyQueueProperties_;
  ze_command_queue_group_properties_t ComputeQueueProperties_;
  bool CopyQueueAvailable_ = false;
  int CopyQueueGroupOrdinal_ = -1;
  int ComputeQueueGroupOrdinal_ = -1;
  // Queues need ot be created on separate queue group indices in order to be
  // independent from one another. Use this variable to do round-robin
  // distribution across queues every time you create a queue.
  std::mutex NextQueueIndexMtx_;
  unsigned int NextCopyQueueIndex_ = 0;
  unsigned int NextComputeQueueIndex_ = 0;

  ze_command_list_desc_t CommandListComputeDesc_;
  ze_command_list_desc_t CommandListCopyDesc_;

  // Shared immediate command lists, one per hardware queue (ordinal, index).
  // On devices with numQueues==1, all HIP streams map to the same hardware
  // queue and therefore share one CL handle. This eliminates the ~0.45ms
  // per-call overhead of zeCommandListAppendLaunchKernel when switching
  // between different CL handles on Intel Arc.
  struct SharedImmCL {
    ze_command_list_handle_t Handle = nullptr;
    std::shared_ptr<std::mutex> Mutex;
  };
  std::map<uint64_t, SharedImmCL> SharedImmCLs_;
  std::mutex SharedImmCLsMapMtx_;
  void initializeQueueGroupProperties();

  void initializeCopyQueue_();

  // The handle of device properties
  ze_device_properties_t ZeDeviceProps_;

  // Filled if ZE_extension_float_atomics extension is supported.
  ze_float_atomic_ext_properties_t FpAtomicProps_;

  // Access capabilities (RW, ATOMIC, CONCURRENT) of each USM kind, from
  // zeDeviceGetMemoryAccessProperties.
  ze_device_memory_access_properties_t MemAccessProps_;

  CHIPDeviceLevel0(ze_device_handle_t ZeDev, CHIPContextLevel0 *ChipCtx,
                   int Idx);

  ze_command_queue_desc_t getQueueDesc_(int Priority);

public:
  virtual CHIPContextLevel0 *createContext() override { return nullptr; }
  bool copyQueueIsAvailable() { return CopyQueueAvailable_; }
  ze_command_list_desc_t &getCommandListComputeDesc() {
    return CommandListComputeDesc_;
  }
  ze_command_list_desc_t &getCommandListCopyDesc() {
    return CommandListCopyDesc_;
  }
  ze_command_queue_group_properties_t &getComputeQueueProps() {
    return ComputeQueueProperties_;
  }
  ze_command_queue_group_properties_t &getCopyQueueProps() {
    return CopyQueueProperties_;
  }
  ze_command_queue_desc_t
  getNextComputeQueueDesc(int Priority = L0_DEFAULT_QUEUE_PRIORITY);
  ze_command_queue_desc_t
  getNextCopyQueueDesc(int Priority = L0_DEFAULT_QUEUE_PRIORITY);
  ze_command_list_handle_t
  getOrCreateSharedImmCL(ze_context_handle_t ZeCtx,
                         const ze_command_queue_desc_t &QDesc,
                         std::shared_ptr<std::mutex> &OutMtx);

  static CHIPDeviceLevel0 *create(ze_device_handle_t ZeDev,
                                  CHIPContextLevel0 *ChipCtx, int Idx);

  virtual void populateDevicePropertiesImpl() override;
  ze_device_handle_t &get() { return ZeDev_; }

  virtual void resetImpl() override;

  virtual chipstar::Queue *createQueue(chipstar::QueueFlags Flags,
                                       int Priority) override;
  virtual chipstar::Queue *createQueue(const uintptr_t *NativeHandles,
                                       int NumHandles) override;

  ze_device_properties_t *getDeviceProps() { return &(this->ZeDeviceProps_); };
  bool hasOnDemandPaging() const {
    return (ZeDeviceProps_.flags & ZE_DEVICE_PROPERTY_FLAG_ONDEMANDPAGING);
  }

  ze_image_handle_t allocateImage(unsigned int TextureType,
                                  hipChannelFormatDesc Format,
                                  bool NormalizeToFloat, size_t Width,
                                  size_t Height = 0, size_t Depth = 0);

  virtual chipstar::Texture *
  createTexture(const hipResourceDesc *PResDesc, const hipTextureDesc *PTexDesc,
                const struct hipResourceViewDesc *PResViewDesc) override;

  virtual void destroyTexture(chipstar::Texture *TextureObject) override {
    logTrace("CHIPDeviceLevel0::destroyTexture");
    delete TextureObject;
  }

  CHIPModuleLevel0 *compile(const SPVModule &Src) override;

  const ze_float_atomic_ext_properties_t &getFpAtomicProps() const noexcept {
    return FpAtomicProps_;
  }

  const ze_device_memory_access_properties_t &
  getMemAccessProps() const noexcept {
    return MemAccessProps_;
  }
};

class CHIPBackendLevel0 : public chipstar::Backend {
  // Set to true if the driver supports ZE_experimental_module_program
  // extension.
  bool hasExperimentalModuleProgramExt_ = false;

  // Set to true if the driver supports ZE_extension_float_atomics extension.
  bool hasFloatAtomics_ = false;

public:
  std::mutex ActiveCmdListsMtx;
  /**
   * @brief Command lists that are currently being executed. Each FencedCmdList
   * contains a fence which gets signalled once the regular command list has
   * finished execution. This is used to recycle the command list.
   * @see CHIPEventMonitorLevel0::checkCmdLists
   */
  std::vector<Borrowed<FencedCmdList>> ActiveCmdLists;

  virtual chipstar::ExecItem *createExecItem(dim3 GirdDim, dim3 BlockDim,
                                             size_t SharedMem,
                                             hipStream_t ChipQueue) override;

  virtual void uninitialize() override;

  void initializeCommon(ze_driver_handle_t ZeDriver);

  virtual void initializeImpl() override;

  virtual void initializeFromNative(const uintptr_t *NativeHandles,
                                    int NumHandles) override;

  virtual std::string getDefaultJitFlags() override;

  virtual int ReqNumHandles() override { return 4; }

  virtual chipstar::Queue *createCHIPQueue(chipstar::Device *ChipDev) override {
    CHIPDeviceLevel0 *ChipDevLz = (CHIPDeviceLevel0 *)ChipDev;
    auto Q = new CHIPQueueLevel0(ChipDevLz);

    return Q;
  }

  virtual std::shared_ptr<chipstar::Event>
  createEventShared(chipstar::Context *ChipCtx, chipstar::EventFlags Flags,
                    std::string Msg) override;

  /**
   * @brief Create an event with a dedicated event pool (not from shared pool).
   *
   * This is a workaround for Intel Data Center GPU Max (Ponte Vecchio) driver
   * bug where events used on immediate command lists cannot be reused as wait
   * events on regular command lists. Callback events need dedicated pools.
   *
   * @param ChipCtx Context to create event in
   * @param Msg Debug message for the event
   * @return Shared pointer to the new event with its own pool
   */
  std::shared_ptr<chipstar::Event>
  createEventDedicated(chipstar::Context *ChipCtx, std::string Msg);

  virtual chipstar::Event *
  createEvent(chipstar::Context *ChipCtx,
              chipstar::EventFlags Flags = chipstar::EventFlags()) override;

  virtual chipstar::CallbackData *
  createCallbackData(hipStreamCallback_t Callback, void *UserData,
                     chipstar::Queue *ChipQueue) override {
    return new CHIPCallbackDataLevel0(Callback, UserData, ChipQueue);
  }

  virtual chipstar::EventMonitor *createEventMonitor_() override {
    auto Evm = new CHIPEventMonitorLevel0();
    Evm->start();
    return Evm;
  }

  virtual hipEvent_t getHipEvent(void *NativeEvent) override;
  virtual void *getNativeEvent(hipEvent_t HipEvent) override;

  bool hasExperimentalModuleProgramExt() const noexcept {
    return hasExperimentalModuleProgramExt_;
  }

  bool hasFloatAtomicsExt() const noexcept { return hasFloatAtomics_; }

}; // CHIPBackendLevel0

#endif
