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

/**
 * @file CHIPException.hh
 * @author Paulius Velesko (pvelesko@pglc.io)
 * @brief Header defining CHIP Exceptions
 * @version 0.1
 * @date 2021-08-19
 *
 * @copyright Copyright (c) 2021
 *
 */
#ifndef CHIP_EXCEPTION_HH
#define CHIP_EXCEPTION_HH

#include "hip/hip_runtime_api.h"
#include "CHIPBindingsInternal.hh"
#include "logging.hh"
#include <string>
#include <execinfo.h>
#include <cxxabi.h>
#include <dlfcn.h>
#include <atomic>
#include <unistd.h>
#include <exception>
#include <new>

class CHIPError {
  std::string Msg_;
  hipError_t Err_;

public:
  CHIPError(std::string Msg = "", hipError_t Err = hipErrorUnknown)
      : Msg_(Msg), Err_(Err) {}
  virtual hipError_t toHIPError() { return Err_; }

  std::string getMsgStr() { return Msg_.c_str(); }
  std::string getErrStr() { return std::string(hipGetErrorNameInternal(Err_)); }
};

#define CHIPERR_LOG_AND_THROW(msg, errtype)                                    \
  do {                                                                         \
    logError("{} ({}) in {}:{}:{}\n", CHIPError(msg, errtype).getErrStr(),     \
             CHIPError(msg, errtype).getMsgStr(), __FILE__, __LINE__,          \
             __func__);                                                        \
    throw CHIPError(msg, errtype);                                             \
  } while (0)

#define CHIPERR_LOG_AND_ABORT(msg)                                             \
  do {                                                                         \
    logError("{} in {}:{}:{}\n", msg, __FILE__, __LINE__, __func__);           \
    void *callstack[128];                                                      \
    int frames = backtrace(callstack, 128);                                    \
    char **strs = backtrace_symbols(callstack, frames);                        \
    for (int i = 0; i < frames; ++i) {                                         \
      Dl_info info;                                                            \
      if (dladdr(callstack[i], &info)) {                                       \
        char *demangled = NULL;                                                \
        int status;                                                            \
        demangled = abi::__cxa_demangle(info.dli_sname, NULL, 0, &status);     \
        logError("#{} {}", i, demangled ? demangled : info.dli_sname,          \
                 info.dli_fname);                                              \
        free(demangled);                                                       \
      } else {                                                                 \
        logError("#{} {}", i, strs[i]);                                        \
      }                                                                        \
    }                                                                          \
    free(strs);                                                                \
    std::abort();                                                              \
  } while (0)

// Set at process exit: HIP calls fail from then on.
extern std::atomic<bool> ChipExiting;
// HIP calls in progress; exit waits for them to return.
extern std::atomic<int> ChipCallsInFlight;

// The thread running exit, or one whose call was already held.
inline bool &failsFastAtExit() {
  thread_local bool Fast = false;
  return Fast;
}

// Another thread's call is held first, for longer than exit waits: the process
// normally ends meanwhile, so a thread that outlives main() never sees the error.
[[noreturn]] inline void refuseAtExit(bool Hold) {
  if (Hold && !failsFastAtExit()) {
    failsFastAtExit() = true;
    for (unsigned Left = 120; Left;)
      Left = sleep(Left);
  }
  throw CHIPError("chipStar is shutting down", hipErrorNotInitialized);
}

struct ApiCall {
  // How many of them are this thread's: exit can start inside a HIP call.
  static int &depth() {
    thread_local int Depth = 0;
    return Depth;
  }
  // Counted before the check, so exit either sees the call or the call sees exit.
  explicit ApiCall(bool RefuseAtExit = false) {
    ++ChipCallsInFlight;
    if (RefuseAtExit && ChipExiting) {
      --ChipCallsInFlight;
      // A nested call would be held with its outer call still in flight.
      refuseAtExit(depth() == 0);
    }
    ++depth();
  }
  ~ApiCall() {
    --depth();
    --ChipCallsInFlight;
  }
};

#define CHIP_TRY try { ApiCall InFlight_(true);
#define CHIP_CATCH                                                             \
  }                                                                            \
  catch (CHIPError _status) {                                                  \
    logError("Caught Error: {}", _status.getErrStr());                         \
    RETURN(_status.toHIPError());                                              \
  }                                                                            \
  catch (const std::bad_alloc &) {                                             \
    logError("Caught std::bad_alloc");                                         \
    RETURN(hipErrorOutOfMemory);                                               \
  }                                                                            \
  catch (const std::exception &_e) {                                           \
    logError("Caught exception: {}", _e.what());                               \
    RETURN(hipErrorUnknown);                                                   \
  }

#define CHIP_CATCH_NO_RETURN                                                   \
  }                                                                            \
  catch (CHIPError _status) {                                                  \
    logError(hipGetErrorNameInternal(_status.toHIPError()));                   \
  }                                                                            \
  catch (const std::exception &_e) {                                           \
    logError("Caught exception: {}", _e.what());                               \
  }

#define CHIP_CATCH_RETURN_CODE(code)                                           \
  }                                                                            \
  catch (CHIPError _status) {                                                  \
    logError("Caught Error: {} Returned: {}", _status.getErrStr(),             \
             hipGetErrorNameInternal(code));                                   \
    RETURN(code);                                                              \
  }                                                                            \
  catch (const std::exception &_e) {                                           \
    logError("Caught exception: {} Returned: {}", _e.what(),                   \
             hipGetErrorNameInternal(code));                                   \
    RETURN(code);                                                              \
  }

inline void checkIfNullptr(std::string_view File, int Line,
                           std::string_view Function, int NumArgs, ...) {
  va_list VaArgList;

  va_start(VaArgList, NumArgs);
  while (NumArgs--) {
    if (va_arg(VaArgList, const void *) == nullptr) {
      auto Error = CHIPError("passed in nullptr", hipErrorInvalidValue);
      logError("{} ({}) in {}:{}:{}\n", Error.getErrStr(), Error.getMsgStr(),
               File, Line, Function);
      throw Error;
    }
  }
  va_end(VaArgList);

  return;
}

#define NUMARGS(...) (sizeof((const void *[]){__VA_ARGS__}) / sizeof(void *))
#define NULLCHECK(...)                                                         \
  checkIfNullptr(__FILE__, __LINE__, __func__, NUMARGS(__VA_ARGS__),           \
                 __VA_ARGS__);

#define CHIPASSERT(X)                                                          \
  do {                                                                         \
    if (!(X)) {                                                                \
      std::string Msg = std::string(__FILE__) + ":";                           \
      Msg += std::to_string(__LINE__) + ": Assertion `";                       \
      Msg += #X;                                                               \
      Msg += "' failed.";                                                      \
      CHIPERR_LOG_AND_THROW(Msg, hipErrorTbd);                                 \
    }                                                                          \
  } while (0)

#endif // ifdef guard
