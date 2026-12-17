# Source after unpacking at the fixed prefix embedded in PoCL.
export LLVM_DIR=/opt/chipstar-pocl/llvm
export OCL_ICD_VENDORS=/opt/chipstar-pocl/pocl/etc/OpenCL/vendors
export PATH="$LLVM_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$LLVM_DIR/lib:/opt/chipstar-pocl/pocl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
