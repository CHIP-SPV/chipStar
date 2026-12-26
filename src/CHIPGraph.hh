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
 * @file CHIPGraph.hh
 * @author Paulius Velesko (pvelesko@pglc.io)
 * @brief CHIPGraph Header File
 * @version 0.1
 * @date 2022-11-28
 *
 * @copyright Copyright (c) 2022
 *
 */
#ifndef CHIP_GRAPH_H
#define CHIP_GRAPH_H

#include "common.hh"
#include "CHIPBackend.hh"
#include "hip/hip_runtime_api.h"
#include "CHIPException.hh"
#include "logging.hh"
#include "macros.hh"

namespace chipstar {
class Queue;
class Event;
class ExecItem;
class Device;
} // namespace chipstar

class CHIPGraph;

class CHIPGraphNode : public hipGraphNode {
  friend class CHIPGraph;

protected:
  hipGraphNodeType Type_;
  /// hipGraphNodeSetEnabled switch. It is consulted on the nodes of a
  /// CHIPGraphExec's compiled graph: a disabled node is a no-op at launch.
  bool Enabled_ = true;
  CHIPGraph *Graph_ = nullptr; // owning graph
  // nodes which depend on this node
  std::vector<CHIPGraphNode *> Dependendants_;
  // nodes on which this node depends
  std::vector<CHIPGraphNode *> Dependencies_;
  /**
   * @brief Destroy the CHIPGraphNode object
   * Hidden virtual destructor. Should only be called through derived classes.
   */
  virtual ~CHIPGraphNode() {
    Dependendants_.clear();
    Dependencies_.clear();
  }

  CHIPGraphNode(hipGraphNodeType Type) : Type_(Type) {}

public:
  std::string Msg; // TODO Graphs cleanup
  /// Captured and not dropped from a stream's dependencies since, so
  /// EndCapture requires it to be joined.
  bool MustJoin = false;
  CHIPGraphNode(const CHIPGraphNode &Other)
      : Type_(Other.Type_), Enabled_(Other.Enabled_),
        Dependendants_(Other.Dependendants_),
        Dependencies_(Other.Dependencies_), Msg(Other.Msg) {}

  hipGraphNodeType getType() { return Type_; }
  CHIPGraph *getGraph() const { return Graph_; }
  bool isEnabled() const { return Enabled_; }
  void setEnabled(bool Enabled) { Enabled_ = Enabled; }
  virtual CHIPGraphNode *clone() const = 0;

  /**
   * @brief Depth-first search of the graph.
   * For each node, the function is called recursively on all of its
   * dependencies. Returns all possible paths from this node to root node.
   *
   * @param CurrPath space for the current path
   * @param Paths space for the paths
   */
  void DFS(std::vector<CHIPGraphNode *> CurrPath,
           std::vector<std::vector<CHIPGraphNode *>> &Paths);

  /**
   * @brief Pure virtual method to be overriden by derived classes. This method
   * gets called during graph execution.
   *
   * @param Queue Queue in which to execute this node
   */
  virtual void execute(chipstar::Queue *Queue) const = 0;

  /**
   * @brief Add a dependant to a node.
   *
   * Visualizing the graph, add an edge going up.
   *
   * @param TheNode
   */
  void addDependant(CHIPGraphNode *TheNode) {
    logDebug("{} addDependant() <{} depends on {}>", (void *)this, TheNode->Msg,
             Msg);
    Dependendants_.push_back(TheNode);
  }

  /**
   * @brief Add a dependant to a node.
   *
   * Visualizing the graph, add an edge going up.
   *
   * @param TheNode
   */
  void addDependants(std::vector<CHIPGraphNode *> Nodes) {
    for (auto Node : Nodes) {
      addDependant(Node);
    }
  }

  /**
   * @brief Add a dependency to a node.
   *
   * Visualizing the graph, add an edge going down.
   *
   * @param TheNode
   */
  void addDependency(CHIPGraphNode *TheNode) {
    logDebug("{} addDependency() <{} depends on {}>", (void *)this, Msg,
             TheNode->Msg);
    Dependencies_.push_back(TheNode);
    TheNode->addDependant(this);
  }

  /**
   * @brief  Remove a dependency from a node.
   *
   * Visualizing the graph, remove an edge going down.
   *
   * @param TheNode
   */
  void removeDependency(CHIPGraphNode *TheNode) {
    logDebug("{} removeDependency() <{} depends on {}>", (void *)this, Msg,
             TheNode->Msg);
    auto FoundNode =
        std::find(Dependencies_.begin(), Dependencies_.end(), TheNode);
    if (FoundNode != Dependencies_.end()) {
      Dependencies_.erase(FoundNode);
    } else {
      CHIPERR_LOG_AND_THROW("Failed to find", hipErrorInvalidValue);
    }
  }

  /**
   * @brief  Add a dependency from a node.
   *
   * Visualizing the graph, add an edge going down.
   *
   * @param Dependencies
   * @param Count
   */
  void addDependencies(CHIPGraphNode **Dependencies, int Count) {
    for (int i = 0; i < Count; i++) {
      addDependency(Dependencies[i]);
    }
  }

  /**
   * @brief  Add a dependency from a node.
   *
   * Visualizing the graph, add an edge going down.
   *
   * @param Dependencies
   */
  void addDependencies(std::vector<CHIPGraphNode *> Dependencies) {
    for (auto Node : Dependencies) {
      addDependency(Node);
    }
  }

  /**
   * @brief  Remove multiple dependencies from a node.
   *
   * Visualizing the graph, remove edges going down.
   *
   * @param TheNode
   */
  void removeDependencies(CHIPGraphNode **Dependencies, int Count) {
    for (int i = 0; i < Count; i++) {
      removeDependency(Dependencies[i]);
    }
  }

  /**
   * @brief Remap dependencies of this graph.
   *
   * When a graph gets cloned, all nodes are cloned from this original graph.
   * After the clone, these nodes are identical which includes the fact that all
   * the dependencies(edges) are poiting to nodes in the original graph. Given a
   * map, remap these dependencies to nodes in this graph instead. CloneMap gets
   * generated when CHIPGraph::clone() is executed.
   *
   * @param CloneMap  the map containing relationships of which original node
   * does each cloned node correspond to.
   */
  void updateDependencies(std::map<CHIPGraphNode *, CHIPGraphNode *> CloneMap) {
    std::vector<CHIPGraphNode *> NewDeps;
    for (auto Dep : Dependencies_) {
      auto Found = CloneMap.find(Dep);
      // A dependency on a node of another graph has no clone here, and a
      // graph with such a node can never be scheduled.
      if (Found == CloneMap.end())
        CHIPERR_LOG_AND_THROW("Graph node " + Msg +
                                  " depends on a node outside its graph",
                              hipErrorInvalidValue);
      auto ClonedDep = Found->second;
      logDebug("{} {} Replacing dependency {} with {}", (void *)this, this->Msg,
               (void *)Dep, (void *)ClonedDep);
      NewDeps.push_back(ClonedDep);
    }
    Dependencies_.clear();
    Dependencies_ = NewDeps;
    return;
  }

  /**
   * @brief Remap dependants of this graph.
   *
   * When a graph gets cloned, all nodes are cloned from this original graph.
   * After the clone, these nodes are identical which includes the fact that all
   * the dependencies(edges) are poiting to nodes in the original graph. Given a
   * map, remap these dependants to nodes in this graph instead. CloneMap gets
   * generated when CHIPGraph::clone() is executed.
   *
   * @param CloneMap  the map containing relationships of which original node
   * does each cloned node correspond to.
   */
  void updateDependants(std::map<CHIPGraphNode *, CHIPGraphNode *> CloneMap) {
    std::vector<CHIPGraphNode *> NewDeps;
    for (auto Dep : Dependendants_) {
      auto Found = CloneMap.find(Dep);
      // A dependant in another graph is not part of this graph; the clone
      // keeps only the edges inside it.
      if (Found == CloneMap.end())
        continue;
      auto ClonedDep = Found->second;
      logDebug("{} {} Replacing dependant {} with {}", (void *)this, this->Msg,
               (void *)Dep, (void *)ClonedDep);
      NewDeps.push_back(ClonedDep);
    }
    Dependendants_.clear();
    Dependendants_ = NewDeps;
    return;
  }

  /**
   * @brief Get the Dependencies object
   *  nodes which depend on this node
   *
   * @return std::vector<CHIPGraphNode *>
   */
  std::vector<CHIPGraphNode *> getDependencies() const { return Dependencies_; }

  /**
   * @brief Get the Dependants object
   * nodes on which this node depends
   *
   * @return std::vector<CHIPGraphNode *>
   */
  std::vector<CHIPGraphNode *> getDependants() const { return Dependendants_; }
};

class CHIPGraphNodeKernel : public CHIPGraphNode {
private:
  /// A block holding the bytes of the kernel arguments.
  std::vector<char> ArgData_;

  /// pointer to start of the kernel argument data for each kernel argument.
  std::vector<void *> ArgList_;

  hipKernelNodeParams Params_;
  chipstar::ExecItem *ExecItem_ = nullptr;

public:
  /// Stored for Get/CopyAttributes; no backend acts on these hints.
  struct Attributes {
    hipAccessPolicyWindow AccessPolicyWindow;
    int Cooperative;
    int Priority;
  } Attrs{};

  CHIPGraphNodeKernel(const CHIPGraphNodeKernel &Other);

  CHIPGraphNodeKernel(const hipKernelNodeParams *TheParams);

  CHIPGraphNodeKernel(const void *HostFunction, dim3 GridDim, dim3 BlockDim,
                      void **Args, size_t SharedMem);

  virtual ~CHIPGraphNodeKernel() override;

  virtual void execute(chipstar::Queue *Queue) const override;

  hipKernelNodeParams getParams() const { return Params_; }

  std::string getKernelName() const;

  /**
   * @brief Set the kernel, launch configuration and arguments.
   *
   * Copies the argument bytes, so Params.kernelParams only has to stay valid
   * for the call, and rebuilds the exec item so that the next execute()
   * launches with these parameters.
   */
  void setParams(const hipKernelNodeParams &Params);
  /**
   * @brief Createa a copy of this node
   * Must copy over all the arguments
   * Must copy over all the dependencies.
   * Copying over the dependencies is important because CHIPGraph::clone() uses
   * them to remap onto new nodes
   *
   * @return CHIPGraphNode*
   */
  virtual CHIPGraphNode *clone() const override;
};

class CHIPGraphNodeMemcpy : public CHIPGraphNode {
private:
  hipMemcpy3DParms Params_{};

  void *Dst_ = nullptr;
  const void *Src_ = nullptr;
  size_t Count_ = 0;
  hipMemcpyKind Kind_ = hipMemcpyDefault;

public:
  CHIPGraphNodeMemcpy(const CHIPGraphNodeMemcpy &Other)
      : CHIPGraphNode(Other), Params_(Other.Params_), Dst_(Other.Dst_),
        Src_(Other.Src_), Count_(Other.Count_), Kind_(Other.Kind_) {}

  CHIPGraphNodeMemcpy(hipMemcpy3DParms Params)
      : CHIPGraphNode(hipGraphNodeTypeMemcpy), Params_(Params) {}
  CHIPGraphNodeMemcpy(const hipMemcpy3DParms *Params)
      : CHIPGraphNode(hipGraphNodeTypeMemcpy) {
    setParams(Params);
  }

  // 1D MemCpy
  CHIPGraphNodeMemcpy(void *Dst, const void *Src, size_t Count,
                      hipMemcpyKind Kind)
      : CHIPGraphNode(hipGraphNodeTypeMemcpy), Dst_(Dst), Src_(Src),
        Count_(Count), Kind_(Kind) {}

  virtual ~CHIPGraphNodeMemcpy() override {}

  hipMemcpy3DParms getParams() { return Params_; }
  bool is1D() const { return Dst_ && Src_; }
  hipMemcpyKind getKind() const { return is1D() ? Kind_ : Params_.kind; }

  // 1D MemCpy
  void setParams(void *Dst, const void *Src, size_t Count, hipMemcpyKind Kind) {
    Dst_ = Dst;
    Src_ = Src;
    Count_ = Count;
    Kind_ = Kind;
  }

  void setParams(const hipMemcpy3DParms *Params) {
    Params_.srcArray = Params->srcArray;
    // if(Params->srcArray)
    // memcpy(Params_.srcArray, Params->srcArray, sizeof(hipArray_t));
    memcpy(&Params_.srcPos, &(Params->srcPos), sizeof(hipPos));
    memcpy(&Params_.srcPtr, &(Params->srcPtr), sizeof(hipPitchedPtr));
    Params_.dstArray = Params->dstArray;
    // if(Params->dstArray)
    //   memcpy(Params_.dstArray, Params->dstArray, sizeof(hipArray_t));
    memcpy(&Params_.dstPos, &(Params->dstPos), sizeof(hipPos));
    memcpy(&Params_.dstPtr, &(Params->dstPtr), sizeof(hipPitchedPtr));
    memcpy(&Params_.extent, &(Params->extent), sizeof(hipExtent));
    memcpy(&Params_.kind, &(Params->kind), sizeof(hipMemcpyKind));
  }

  virtual void execute(chipstar::Queue *Queue) const override;

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeMemcpy(*this);
    return NewNode;
  }
};

class CHIPGraphNodeMemset : public CHIPGraphNode {
private:
  hipMemsetParams Params_;

public:
  CHIPGraphNodeMemset(const CHIPGraphNodeMemset &Other)
      : CHIPGraphNode(Other), Params_(Other.Params_) {}

  CHIPGraphNodeMemset(const hipMemsetParams Params)
      : CHIPGraphNode(hipGraphNodeTypeMemset), Params_(Params) {}

  CHIPGraphNodeMemset(const hipMemsetParams *Params)
      : CHIPGraphNode(hipGraphNodeTypeMemset), Params_(*Params) {}

  virtual ~CHIPGraphNodeMemset() override {}

  hipMemsetParams getParams() { return Params_; }
  void setParams(const hipMemsetParams *Params) { Params_ = *Params; }

  virtual void execute(chipstar::Queue *Queue) const override;
  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeMemset(*this);
    return NewNode;
  }
};

class CHIPGraphNodeHost : public CHIPGraphNode {
private:
  hipHostNodeParams Params_;

public:
  CHIPGraphNodeHost(const CHIPGraphNodeHost &Other)
      : CHIPGraphNode(Other), Params_(Other.Params_) {}

  CHIPGraphNodeHost(const hipHostNodeParams *Params)
      : CHIPGraphNode(hipGraphNodeTypeHost), Params_(*Params) {}

  virtual ~CHIPGraphNodeHost() override {}

  virtual void execute(chipstar::Queue *Queue) const override;

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeHost(*this);
    return NewNode;
  }

  void setParams(const hipHostNodeParams *Params) { Params_ = *Params; }

  hipHostNodeParams getParams() { return Params_; }
};

class CHIPGraphNodeGraph : public CHIPGraphNode {
private:
  /// The node's own copy of the child graph, cloned at construction and by
  /// setGraph(), so the graph the caller passed in can be edited, destroyed
  /// or even be the parent graph itself without affecting this node.
  CHIPGraph *SubGraph_;

public:
  CHIPGraphNodeGraph(const CHIPGraph *Graph);

  CHIPGraphNodeGraph(const CHIPGraphNodeGraph &Other);

  virtual ~CHIPGraphNodeGraph() override;

  virtual void execute(chipstar::Queue *Queue) const override;

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeGraph(*this);
    return NewNode;
  }

  /// Replace the embedded graph with a clone of Graph.
  void setGraph(const CHIPGraph *Graph);

  CHIPGraph *getGraph() { return SubGraph_; }
};

class CHIPGraphNodeEmpty : public CHIPGraphNode {
public:
  CHIPGraphNodeEmpty(const CHIPGraphNodeEmpty &Other) : CHIPGraphNode(Other) {}

  CHIPGraphNodeEmpty() : CHIPGraphNode(hipGraphNodeTypeEmpty) {}

  virtual ~CHIPGraphNodeEmpty() override {}

  virtual void execute(chipstar::Queue *Queue) const override {
    logDebug("Executing empty node");
  }

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeEmpty(*this);
    return NewNode;
  }
};

class CHIPGraphNodeWaitEvent : public CHIPGraphNode {
private:
  chipstar::Event *Event_;

public:
  CHIPGraphNodeWaitEvent(chipstar::Event *Event)
      : CHIPGraphNode(hipGraphNodeTypeWaitEvent), Event_(Event) {}

  CHIPGraphNodeWaitEvent(const CHIPGraphNodeWaitEvent &Other)
      : CHIPGraphNode(Other), Event_(Other.Event_) {}

  virtual ~CHIPGraphNodeWaitEvent() override {}

  virtual void execute(chipstar::Queue *Queue) const override;

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeWaitEvent(*this);
    return NewNode;
  }

  chipstar::Event *getEvent() { return Event_; }
  void setEvent(chipstar::Event *Event) { Event_ = Event; }
};

class CHIPGraphNodeEventRecord : public CHIPGraphNode {
private:
  chipstar::Event *Event_;

public:
  CHIPGraphNodeEventRecord(chipstar::Event *Event)
      : CHIPGraphNode(hipGraphNodeTypeEventRecord), Event_(Event){};

  CHIPGraphNodeEventRecord(const CHIPGraphNodeEventRecord &Other)
      : CHIPGraphNode(Other), Event_(Other.Event_) {}

  virtual ~CHIPGraphNodeEventRecord() override {}

  virtual void execute(chipstar::Queue *Queue) const override;

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeEventRecord(*this);
    return NewNode;
  }

  void setEvent(chipstar::Event *NewEvent) { Event_ = NewEvent; }

  chipstar::Event *getEvent() { return Event_; }
};

class CHIPGraphNodeMemcpyFromSymbol : public CHIPGraphNode {
private:
  void *Dst_;
  void *Symbol_;
  size_t SizeBytes_;
  size_t Offset_;
  hipMemcpyKind Kind_;

public:
  CHIPGraphNodeMemcpyFromSymbol(void *Dst, const void *Symbol, size_t SizeBytes,
                                size_t Offset, hipMemcpyKind Kind)
      : CHIPGraphNode(hipGraphNodeTypeMemcpyFromSymbol), Dst_(Dst),
        Symbol_(const_cast<void *>(Symbol)), SizeBytes_(SizeBytes),
        Offset_(Offset), Kind_(Kind) {}

  CHIPGraphNodeMemcpyFromSymbol(const CHIPGraphNodeMemcpyFromSymbol &Other)
      : CHIPGraphNode(Other), Dst_(Other.Dst_), Symbol_(Other.Symbol_),
        SizeBytes_(Other.SizeBytes_), Offset_(Other.Offset_),
        Kind_(Other.Kind_) {}

  virtual ~CHIPGraphNodeMemcpyFromSymbol() override {}

  virtual void execute(chipstar::Queue *Queue) const override;

  hipMemcpyKind getKind() const { return Kind_; }

  void setParams(void *Dst, const void *Symbol, size_t SizeBytes, size_t Offset,
                 hipMemcpyKind Kind) {
    Dst_ = Dst;
    Symbol_ = const_cast<void *>(Symbol);
    SizeBytes_ = SizeBytes;
    Offset_ = Offset;
    Kind_ = Kind;
  }

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeMemcpyFromSymbol(*this);
    return NewNode;
  }
};

class CHIPGraphNodeMemcpyToSymbol : public CHIPGraphNode {
private:
  void *Src_;
  void *Symbol_;
  size_t SizeBytes_;
  size_t Offset_;
  hipMemcpyKind Kind_;

public:
  CHIPGraphNodeMemcpyToSymbol(void *Src, const void *Symbol, size_t SizeBytes,
                              size_t Offset, hipMemcpyKind Kind)
      : CHIPGraphNode(hipGraphNodeTypeMemcpyToSymbol), Src_(Src),
        Symbol_(const_cast<void *>(Symbol)), SizeBytes_(SizeBytes),
        Offset_(Offset), Kind_(Kind) {}

  CHIPGraphNodeMemcpyToSymbol(const CHIPGraphNodeMemcpyToSymbol &Other)
      : CHIPGraphNode(Other), Src_(Other.Src_), Symbol_(Other.Symbol_),
        SizeBytes_(Other.SizeBytes_), Offset_(Other.Offset_),
        Kind_(Other.Kind_) {}

  virtual ~CHIPGraphNodeMemcpyToSymbol() override {}

  virtual void execute(chipstar::Queue *Queue) const override;

  hipMemcpyKind getKind() const { return Kind_; }

  virtual CHIPGraphNode *clone() const override {
    auto NewNode = new CHIPGraphNodeMemcpyToSymbol(*this);
    return NewNode;
  }

  void setParams(void *Src, const void *Symbol, size_t SizeBytes, size_t Offset,
                 hipMemcpyKind Kind) {
    Src_ = Src;
    Symbol_ = const_cast<void *>(Symbol);
    SizeBytes_ = SizeBytes;
    Offset_ = Offset;
    Kind_ = Kind;
  }
};

/// Device memory of a MemAlloc node; freed once no node holds it and it is not
/// live. Guarded by ApiMtx.
class CHIPGraphMem : public std::enable_shared_from_this<CHIPGraphMem> {
  void *Ptr_;
  size_t Size_;
  chipstar::Device *Dev_;
  /// Self reference held between a launch and the free of the allocation.
  std::shared_ptr<CHIPGraphMem> Live_;

  CHIPGraphMem(void *Ptr, size_t Size, chipstar::Device *Dev);

public:
  ~CHIPGraphMem();
  /// Returns nullptr if the device is out of memory.
  static std::shared_ptr<CHIPGraphMem> allocate(chipstar::Device *Dev,
                                                size_t Size);
  /// Returns nullptr if Ptr is not a graph allocation.
  static std::shared_ptr<CHIPGraphMem> find(void *Ptr);
  /// Bytes of graph memory on a device; every reserved byte is also used.
  struct Usage {
    size_t Current, UsedHigh, ReservedHigh;
  };
  static Usage &usage(chipstar::Device *Dev);
  void *getPtr() const { return Ptr_; }
  bool isLive() const { return Live_ != nullptr; }
  void beginLifetime() { Live_ = shared_from_this(); }
  /// Waits for the owner device. Returns false if the allocation is not live.
  bool endLifetime();
};

class CHIPGraphNodeMemAlloc : public CHIPGraphNode {
  hipMemAllocNodeParams Params_;
  std::shared_ptr<CHIPGraphMem> Mem_;

public:
  CHIPGraphNodeMemAlloc(const hipMemAllocNodeParams &Params,
                        std::shared_ptr<CHIPGraphMem> Mem)
      : CHIPGraphNode(hipGraphNodeTypeMemAlloc), Params_(Params), Mem_(Mem) {}

  virtual void execute(chipstar::Queue *Queue) const override {
    Mem_->beginLifetime();
  }
  virtual CHIPGraphNode *clone() const override {
    return new CHIPGraphNodeMemAlloc(*this);
  }
  const hipMemAllocNodeParams &getParams() const { return Params_; }
  bool isLive() const { return Mem_->isLive(); }
  /// Drop the node's hold on the memory; the node can no longer run.
  void release() { Mem_.reset(); }
};

class CHIPGraphNodeMemFree : public CHIPGraphNode {
  void *Ptr_;

public:
  CHIPGraphNodeMemFree(void *Ptr)
      : CHIPGraphNode(hipGraphNodeTypeMemFree), Ptr_(Ptr) {}

  virtual void execute(chipstar::Queue *Queue) const override;
  virtual CHIPGraphNode *clone() const override {
    return new CHIPGraphNodeMemFree(*this);
  }
  void *getPtr() const { return Ptr_; }
};

/// Reference counts behind a hipUserObject_t; all access is under ApiMtx.
struct CHIPUserObject {
  void *Ptr;
  hipHostFn_t Destroy;
  size_t UserRefs;
  size_t GraphRefs = 0;

  static hipUserObject_t create(void *Ptr, hipHostFn_t Destroy, size_t Refs);
  /// Returns nullptr for an object which has already been destroyed.
  static CHIPUserObject *find(hipUserObject_t Handle);
  /// Queue the destructor if no references are left.
  static void reap(hipUserObject_t Handle);
};

/// Runs queued destructors; declare before taking ApiMtx so they run unlocked.
struct CHIPUserObjectReaper {
  ~CHIPUserObjectReaper();
};

class CHIPGraph : public ihipGraph {
protected:
  // User object references owned by this graph.
  std::map<hipUserObject_t, size_t> UserObjects_;
  std::vector<CHIPGraphNode *> Nodes_;
  // Map the pointers Original -> Clone
  std::map<CHIPGraphNode *, CHIPGraphNode *> CloneMap_;

public:
  CHIPGraph(const CHIPGraph &OriginalGraph);
  CHIPGraph() {}
  ~CHIPGraph() {
    for (auto *Node : Nodes_)
      if (Node->getType() == hipGraphNodeTypeMemAlloc)
        static_cast<CHIPGraphNodeMemAlloc *>(Node)->release();
  }
  /// Alive while the executable graph made last from this graph is.
  std::weak_ptr<void> ExecToken;
  bool hasMemNodes() const {
    return std::any_of(Nodes_.begin(), Nodes_.end(), [](CHIPGraphNode *Node) {
      return Node->getType() == hipGraphNodeTypeMemAlloc ||
             Node->getType() == hipGraphNodeTypeMemFree;
    });
  }
  void retainUserObject(hipUserObject_t Handle, size_t Count, bool Move);
  void releaseUserObject(hipUserObject_t Handle, size_t Count);
  /// Drop the references of this graph and of its child graphs.
  void releaseUserObjects();
  void addNode(CHIPGraphNode *TheNode);
  void removeNode(CHIPGraphNode *TheNode);
  /**
   * @brief Lookup a cloned(instantiated) node using a pointer to the original
   * node
   *
   * @param OriginalNode pointer to the node which was present in CHIPGraph at
   * the time of instantiation of CHIPGraph to CHIPGraphExec
   * @return CHIPGraphNode* pointer to the resulting node in CHIPGraphExec which
   * corresponds to the original node
   */
  CHIPGraphNode *nodeLookup(CHIPGraphNode *OriginalNode) {
    if (!CloneMap_.count(OriginalNode)) {
      return nullptr;
    }
    return CloneMap_[OriginalNode];
  }
  std::vector<CHIPGraphNode *> getLeafNodes();
  std::vector<CHIPGraphNode *> getRootNodes();
  CHIPGraphNode *getClonedNodeFromOriginal(CHIPGraphNode *OriginalNode) {
    if (!CloneMap_.count(OriginalNode)) {
      CHIPERR_LOG_AND_THROW("Failed to find the node in clone", hipErrorTbd);
    } else {
      return CloneMap_[OriginalNode];
    }
  }

  std::vector<CHIPGraphNode *> &getNodes() { return Nodes_; }

  /**
   * @brief Write the graph in DOT format (hipGraphDebugDotPrint).
   *
   * @param Out stream to write to
   * @param Flags hipGraphDebugDotFlags selecting the per-node details
   */
  void writeDot(std::ostream &Out, unsigned Flags);

  /**
   * @brief Collect the graph's edges as (from, to) pairs.
   * A node's dependencies are the nodes it runs after, so each dependency
   * is the from end of an edge that ends at the node.
   */
  std::vector<std::pair<CHIPGraphNode *, CHIPGraphNode *>> getEdges() {
    std::set<std::pair<CHIPGraphNode *, CHIPGraphNode *>> Edges;
    for (auto Node : Nodes_) {
      for (auto Dep : Node->getDependencies()) {
        auto FromToPair =
            std::pair<CHIPGraphNode *, CHIPGraphNode *>(Dep, Node);
        Edges.insert(FromToPair);
      }
    }

    return std::vector<std::pair<CHIPGraphNode *, CHIPGraphNode *>>(
        Edges.begin(), Edges.end());
  };

  /**
   * @brief Verify/Find node in a graph.
   * HIP API gives const handles to nodes. We can use this function to
   * verify that the node exists in this graph and return the non-const handle.
   *
   * @param Node the node to find in this graph
   * @return CHIPGraphNode*  the non-const handle of this found node.
   */
  CHIPGraphNode *findNode(CHIPGraphNode *Node) {
    auto FoundNode = std::find(Nodes_.begin(), Nodes_.end(), Node);
    if (FoundNode != Nodes_.end()) {
      return *FoundNode;
    } else {
      return nullptr;
    }
  }
};

class CHIPGraphExec : public hipGraphExec {
protected:
  CHIPGraph *OriginalGraph_;
  CHIPGraph CompiledGraph_;

  /**
   * @brief each element in this queue represents represents a sequence of nodes
   * that can be submitted to one or more queues
   *
   */
  std::queue<std::vector<CHIPGraphNode *>> ExecQueues_;

  /**
   * @brief remove unnecessary dependencies
   * for leaf node in graph:
   *   for each dependency in node:
   *     1. traverse from node to root, constructing a vector of nodes visited
   *   for each traversal vector:
   *     1. traverse from node to root, constructing a vector of nodes visited
   *
   *
   */
  void pruneGraph_();

public:
  CHIPGraphExec(CHIPGraph *Graph)
      : OriginalGraph_(Graph), /* Copy the pointer to the original graph */
        CompiledGraph_(CHIPGraph(*Graph)) /* invoke the copy constructor to make
                                             a clone of the graph */
  {}

  ~CHIPGraphExec() { releaseUserObjects(); }

  // launch() is synchronous, so no launch can still be using them.
  void releaseUserObjects() { CompiledGraph_.releaseUserObjects(); }

  std::shared_ptr<void> Token = std::make_shared<char>();

  void launch(chipstar::Queue *Queue);

  CHIPGraph *getOriginalGraphPtr() const { return OriginalGraph_; }

  /**
   * @brief Look up the executable copy of a node of the original graph.
   *
   * @param OriginalNode handle of a node in the graph this executable graph
   * was instantiated from
   * @return CHIPGraphNode* the corresponding node in the compiled graph, or
   * nullptr if the node was not part of the graph at instantiation
   */
  CHIPGraphNode *getExecNode(CHIPGraphNode *OriginalNode) {
    return CompiledGraph_.nodeLookup(OriginalNode);
  }

  /**
   * @brief Optimize and generate ExecQueues_
   *
   * This method will first call PruneGraph and then generate an executable
   * queue. Executable queue is made up of sets of nodes. All members of the
   * aforementioned set can be executed simultanously in no particular order.
   * @see PruneGraph
   *
   */
  void compile();
};

#endif // include guard
