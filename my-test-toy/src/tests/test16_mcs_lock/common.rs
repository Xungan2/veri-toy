use builtin_macros::*;

pub use super::{
    types::*,
};

verus!{

pub open spec fn valid_cpu(cpu_num: CpuId, cpu: CpuId) -> bool {
    0 <= cpu < cpu_num
}

pub open spec fn valid_cpu_or_null(cpu_num: CpuId, cpu: CpuId) -> bool {
    0 <= cpu <= cpu_num
}

}

verus!{

#[is_variant]
pub enum NodeState {
    Void,
    Initialized,
    FetchedGlobalTail(CpuId),
    BusyLooping,
    BusyLoopEnd,
    Locking,
    ReleaseStart,
    NextLooping,
    NextLoopEnd,
    FetchedNodeNext(CpuId),
}

impl NodeState {
    pub open spec fn is_enqueue(&self) -> bool {
        self.is_FetchedGlobalTail()
    }

    pub open spec fn get_prev(&self) -> CpuId 
        recommends
            self.is_enqueue(),
    {
        self.get_FetchedGlobalTail_0()
    }

    pub open spec fn in_queue(&self) -> bool {
        !self.is_Void() && !self.is_Initialized()
    }

    pub open spec fn is_locking(&self) -> bool {
        self.is_Locking() ||
        self.is_ReleaseStart() ||
        self.is_NextLooping() ||
        self.is_NextLoopEnd() ||
        self.is_FetchedNodeNext()
    }
}

#[is_variant]
pub enum AtomicNodeState {
    Void,
    Waiting,
    Locking,
}

impl AtomicNodeState {
    pub open spec fn in_queue(&self) -> bool {
        self.is_Waiting() || self.is_Locking()
    }
}

}