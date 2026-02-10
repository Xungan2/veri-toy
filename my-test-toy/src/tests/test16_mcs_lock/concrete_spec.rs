use builtin::*;
use builtin_macros::*;
use state_machines_macros::tokenized_state_machine;
use vstd::prelude::*;

use super::common::*;

verus!{

tokenized_state_machine!{

McsLockSpec {

fields {
    #[sharding(constant)]
    pub cpu_num: CpuId,

    // #[sharding(constant)]
    // pub user_inv: Set<T>,

    // #[sharding(storage_option)]
    // pub storage: Option<T>,

    #[sharding(variable)]
    pub global_tail: CpuId,

    #[sharding(map)]
    pub nexts: Map<CpuId, CpuId>,

    #[sharding(map)]
    pub busy_flags: Map<CpuId, bool>,

    #[sharding(map)]
    pub node_states: Map<CpuId, NodeState>, // Local state

    // Auxiliary
    #[sharding(not_tokenized)]
    pub head: int,

    #[sharding(not_tokenized)]
    pub tail: int,

    #[sharding(not_tokenized)]
    pub queue: Seq<CpuId>,

    #[sharding(not_tokenized)]
    pub in_queues: Map<CpuId, bool>,

    #[sharding(not_tokenized)]
    pub indexs: Map<CpuId, int>,
}

// Well-formness

pub open spec fn rel_queue(&self) -> Seq<CpuId> {
    self.queue.subrange(self.head as int, self.tail as int)
}

pub open spec fn valid_cpu_pair(&self, cpu1: CpuId, cpu2: CpuId) -> bool {
    &&& cpu1 != cpu2
    &&& valid_cpu(self.cpu_num, cpu1)
    &&& valid_cpu(self.cpu_num, cpu2)
}

pub open spec fn valid_cpu_pair_in_queue(&self, cpu1: CpuId, cpu2: CpuId) -> bool {
    &&& cpu1 != cpu2
    &&& valid_cpu(self.cpu_num, cpu1)
    &&& valid_cpu(self.cpu_num, cpu2)
    &&& self.in_queues[cpu1]
    &&& self.in_queues[cpu2]
}

pub open spec fn queue_slot_valid(&self, i: int) -> bool {
    valid_cpu(self.cpu_num, self.queue[i])
}

#[invariant]
pub fn wf_global_tail(&self) -> bool {
    valid_cpu_or_null(self.cpu_num, self.global_tail)
}

#[invariant]
pub fn wf_nexts(&self) -> bool {
    &&& forall |cpu: CpuId| #![auto]
        self.nexts.dom().contains(cpu) <==> valid_cpu(self.cpu_num, cpu)
    &&& forall |cpu: CpuId| #![auto] self.nexts.dom().contains(cpu) ==>
        valid_cpu_or_null(self.cpu_num, self.nexts[cpu])
}

#[invariant]
pub fn wf_busy_flags(&self) -> bool {
    forall |cpu: CpuId| #![auto]
        self.busy_flags.dom().contains(cpu) <==> valid_cpu(self.cpu_num, cpu)
}

#[invariant]
pub fn wf_node_states(&self) -> bool {
    &&& forall |cpu: CpuId| #![auto]
        self.node_states.dom().contains(cpu) <==> valid_cpu(self.cpu_num, cpu)
    &&& forall |cpu: CpuId| #![auto] self.node_states.dom().contains(cpu) ==> {
        match self.node_states[cpu] {
            NodeState::FetchedGlobalTail(prev) => 
                valid_cpu_or_null(self.cpu_num, prev),
            NodeState::FetchedNodeNext(next) => 
                valid_cpu(self.cpu_num, next),
            _ => true,
        }
    }
}

#[invariant]
pub fn wf_queue(&self) -> bool {
    &&& 0 <= self.head <= self.tail
    &&& self.tail == self.queue.len()
    
    &&& forall |i: int| 0 <= i < self.queue.len() ==>
        #[trigger] self.queue_slot_valid(i)
    &&& forall |i: int| #![auto] self.head <= i < self.tail ==> {
        &&& self.in_queues[self.queue[i]]
        &&& self.indexs[self.queue[i]] == i
    }

    &&& forall |cpu: CpuId| #![auto]
        self.in_queues.dom().contains(cpu) <==> valid_cpu(self.cpu_num, cpu)
    &&& forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] <==> self.node_states[cpu].in_queue()
    }
    &&& forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] ==> self.rel_queue().contains(cpu)
    }

    &&& forall |cpu: CpuId| #![auto]
        self.indexs.dom().contains(cpu) <==> valid_cpu(self.cpu_num, cpu)
    &&& forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] ==> {
            &&& self.queue[self.indexs[cpu]] == cpu
            &&& self.head <= self.indexs[cpu] < self.tail
        }
    }
}

// Invariants we should prove

#[invariant]
pub fn inv_queue_no_duplicates(&self) -> bool {
    self.rel_queue().no_duplicates()
}

#[invariant]
pub fn inv_node_in_queue(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.rel_queue().contains(cpu) <==> self.node_states[cpu].in_queue()
    }
}

#[invariant]
pub fn inv_locking_is_head(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_locking() ==> {
            &&& self.rel_queue().len() > 0
            &&& self.rel_queue().first() == cpu
        }
    }
}

#[invariant]
pub fn inv_mutual_exclusion(&self) -> bool {
    forall |cpu1: CpuId, cpu2: CpuId| #![auto]
        valid_cpu(self.cpu_num, cpu1) &&
        valid_cpu(self.cpu_num, cpu2) &&
        self.node_states[cpu1].is_locking() &&
        self.node_states[cpu2].is_locking() ==> cpu1 == cpu2
}

// Auxiliary invariants

// Invariants: non duplication

#[invariant]
pub fn inv_nexts_no_duplicates(&self) -> bool {
    forall |cpu1: CpuId, cpu2: CpuId| #![auto]
        self.valid_cpu_pair_in_queue(cpu1, cpu2) &&
        self.nexts[cpu1] != self.cpu_num &&
        self.nexts[cpu2] != self.cpu_num ==> 
            self.nexts[cpu1] != self.nexts[cpu2]
}

#[invariant]
pub fn inv_indexs_no_duplicates(&self) -> bool {
    forall |cpu1: CpuId, cpu2: CpuId| #![auto]
        self.valid_cpu_pair_in_queue(cpu1, cpu2) ==>
            self.indexs[cpu1] != self.indexs[cpu2]
}

#[invariant]
pub fn inv_prev_no_duplicates(&self) -> bool {
    forall |cpu1: CpuId, cpu2: CpuId| #![auto]
        self.valid_cpu_pair(cpu1, cpu2) &&
        self.node_states[cpu1].is_enqueue() &&
        self.node_states[cpu2].is_enqueue() ==> 
            self.node_states[cpu1].get_prev() !=
            self.node_states[cpu2].get_prev()
}

// Invariants: what node states implies?

#[invariant]
pub fn inv_state_to_next(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        &&& self.node_states[cpu].is_Initialized() ==> 
            self.nexts[cpu] == self.cpu_num
        &&& self.node_states[cpu].is_NextLoopEnd() ==> {
            &&& self.nexts[cpu] != self.cpu_num
        }
        &&& self.node_states[cpu].is_FetchedNodeNext() ==> {
            &&& self.nexts[cpu] != self.cpu_num
            &&& self.nexts[cpu] == self.node_states[cpu].get_FetchedNodeNext_0()
        }
    }
}

#[invariant]
pub fn inv_state_to_busy_flag(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        &&& self.node_states[cpu].is_Initialized() ==> 
            self.busy_flags[cpu] == true
        &&& self.node_states[cpu].is_FetchedGlobalTail() ==> 
            self.busy_flags[cpu] == true
        &&& self.node_states[cpu].is_BusyLoopEnd() ==> 
            self.busy_flags[cpu] == false
    }
}

// Invariants: real queue

#[invariant]
pub fn inv_rel_queue_len(&self) -> bool {
    self.rel_queue().len() == self.tail - self.head
}

#[invariant]
pub fn inv_rel_queue_head(&self) -> bool {
    self.rel_queue().len() > 0 ==>
        (self.rel_queue().first() == self.queue[self.head])
}

#[invariant]
pub fn inv_rel_queue_tail(&self) -> bool {
    self.rel_queue().len() > 0 ==>
        (self.rel_queue().last() == self.queue[self.tail - 1])
}

#[invariant]
pub fn inv_rel_queue_index(&self) -> bool {
    forall |i: int| #![auto] 0 <= i < self.rel_queue().len() ==>
        self.rel_queue()[i] == self.queue[self.head + i]
}

// Invariants: queue is empty

#[invariant]
pub fn inv_global_tail_to_empty_queue(&self) -> bool {
    (self.global_tail == self.cpu_num) <==> 
        (self.rel_queue() =~= Seq::empty())
}

// Invariants: queue is singleton

#[invariant]
pub fn inv_is_head_and_global_tail_equal(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] &&
        self.global_tail == cpu &&
        self.indexs[cpu] == self.head ==>
            (self.rel_queue() =~= seq![cpu])
    }
}

// Invariants: head of queue

#[invariant]
pub fn inv_enqueue_prev_is_null(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_enqueue() &&
        self.node_states[cpu].get_prev() == self.cpu_num ==> {
            &&& self.rel_queue().len() > 0
            &&& self.rel_queue().first() == cpu
        }
    }
}

#[invariant]
pub fn inv_enqueue_with_prev_is_not_head(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_enqueue() &&
        self.node_states[cpu].get_prev() != self.cpu_num ==> self.rel_queue().first() != cpu
    }
}

#[invariant]
pub fn inv_free_in_queue_is_head(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].in_queue() && 
        (self.busy_flags[cpu] == false) ==> {
            &&& self.rel_queue().len() > 0
            &&& self.rel_queue().first() == cpu
        }
    }
}

// Special case of inv_free_in_queue_is_head
#[invariant]
pub fn inv_busy_loop_end_is_head(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_BusyLoopEnd() ==> {
            &&& self.rel_queue().len() > 0
            &&& self.rel_queue().first() == cpu   
        }
    }
}

// Invariant of inv_locking_is_head
#[invariant]
pub fn inv_locking_index_equals_to_head(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_locking() ==>
            self.indexs[cpu] == self.head
    }
}

// Invariants: tail of queue

#[invariant]
pub fn inv_global_tail_is_queue_tail(&self) -> bool {
    self.global_tail != self.cpu_num ==> {
        &&& self.rel_queue().len() > 0
        &&& self.in_queues[self.global_tail]
        &&& self.indexs[self.global_tail] == self.tail - 1
    }
}

#[invariant]
pub fn inv_global_tail_next_is_null(&self) -> bool {
    self.global_tail != self.cpu_num ==>
        self.nexts[self.global_tail] == self.cpu_num
}

// Invariants: prev-next relationship of indexs of queue

#[invariant]
pub fn inv_queue_indexs_next(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] &&
        self.nexts[cpu] != self.cpu_num ==> {
            let next = self.nexts[cpu];
            self.indexs[cpu] + 1 == self.indexs[next]
        }
    }
}

#[invariant]
pub fn inv_queue_indexs_prev(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_enqueue() &&
        self.node_states[cpu].get_prev() != self.cpu_num ==> {
            let prev = self.node_states[cpu].get_prev();
            self.indexs[prev] + 1 == self.indexs[cpu]
        }
    }
}

// Invariants: relationship of two loops

#[invariant]
pub fn inv_enqueue_state_implies_prev_state(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_enqueue() &&
        self.node_states[cpu].get_prev() != self.cpu_num ==> {
            let prev = self.node_states[cpu].get_prev();
            {
                &&& self.in_queues[prev]
                &&& !self.node_states[prev].is_NextLoopEnd() &&
                    !self.node_states[prev].is_FetchedNodeNext()
            }
        }
    }
}

#[invariant]
pub fn inv_enqueue_state_implies_prev_next_is_null(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_enqueue() &&
        self.node_states[cpu].get_prev() != self.cpu_num ==> {
            let prev = self.node_states[cpu].get_prev();
            self.nexts[prev] == self.cpu_num
        }
    }
}

#[invariant]
pub fn inv_in_queue_next_is_null(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] &&
        self.nexts[cpu] == self.cpu_num &&
        self.global_tail != cpu ==> {
            let next = self.queue[self.indexs[cpu] + 1];
            self.node_states[next].is_FetchedGlobalTail()
        }
    }
}

#[invariant]
pub fn inv_in_queue_with_next(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.in_queues[cpu] &&
        self.nexts[cpu] != self.cpu_num ==>
            self.node_states[self.nexts[cpu]].is_BusyLooping()
    }
}

// End

init!{
    initialize(cpu_num: CpuId) {
        require(cpu_num > 0);
        // require(user_inv.contains(init_t));
        
        init cpu_num = cpu_num;
        // init user_inv = user_inv;
        // init storage = Some(init_t);
        init global_tail = cpu_num;
        init nexts = Map::new(
            |cpu: CpuId| valid_cpu(cpu_num, cpu),
            |cpu: CpuId| cpu_num,
        );
        init busy_flags = Map::new(
            |cpu: CpuId| valid_cpu(cpu_num, cpu),
            |cpu: CpuId| false,
        );
        init node_states = Map::new(
            |cpu: CpuId| valid_cpu(cpu_num, cpu),
            |cpu: CpuId| NodeState::Void,
        );

        init head = 0;
        init tail = 0;
        init queue = Seq::empty();
        init in_queues = Map::new(
            |cpu: CpuId| valid_cpu(cpu_num, cpu),
            |cpu: CpuId| false,
        );
        init indexs = Map::new(
            |cpu: CpuId| valid_cpu(cpu_num, cpu),
            |cpu: CpuId| 0,
        );
    }
}

transition!{ // Local
    acquire_start(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => NodeState::Void ];
        add node_states += [ cpu => NodeState::Initialized ];

        remove nexts -= [ cpu => let _ ];
        add nexts += [ cpu => pre.cpu_num ];

        remove busy_flags -= [ cpu => let _ ];
        add busy_flags += [ cpu => true ];
    }
}

transition!{
    FAS_global_tail(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => NodeState::Initialized ];
        add node_states += [ cpu => NodeState::FetchedGlobalTail(pre.global_tail) ];

        update global_tail = cpu;

        update tail = pre.tail + 1;
        update queue = pre.queue.push(cpu);
        update in_queues = pre.in_queues.insert(cpu, true);
        update indexs = pre.indexs.insert(cpu, pre.tail);
    }
}

transition!{
    enter_busy_loop(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => let NodeState::FetchedGlobalTail(prev) ];
        require(valid_cpu(pre.cpu_num, prev));
        add node_states += [ cpu => NodeState::BusyLooping ];

        remove nexts -= [ prev => let _next ];
        add nexts += [ prev => cpu ];
    }
}

transition!{
    busy_loop_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        have busy_flags >= [ cpu => false ];

        remove node_states -= [ cpu => NodeState::BusyLooping ];
        add node_states += [ cpu => NodeState::BusyLoopEnd ];
    }
}

transition!{
    acquire_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));
        
        remove node_states -= [ cpu => let state ];
        require({
            ||| state.is_FetchedGlobalTail() && 
                state.get_FetchedGlobalTail_0() == pre.cpu_num
            ||| state.is_BusyLoopEnd()
        });
        add node_states += [ cpu => NodeState::Locking ];
    }
}

transition!{ // Local
    release_start(cpu: CpuId) { 
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => NodeState::Locking ];
        add node_states += [ cpu => NodeState::ReleaseStart ];
    }
}

transition!{
    CAS_global_tail(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => NodeState::ReleaseStart ];
        add node_states += [ cpu => NodeState::Void ];

        require(pre.global_tail == cpu);
        update global_tail = pre.cpu_num;

        update head = pre.head + 1;
        update in_queues = pre.in_queues.insert(cpu, false);
    }
}

transition!{
    enter_next_loop(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => NodeState::ReleaseStart ];
        add node_states += [ cpu => NodeState::NextLooping ];
    }
}

transition!{
    next_loop_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => NodeState::NextLooping ];
        add node_states += [ cpu => NodeState::NextLoopEnd ];

        have nexts >= [ cpu => let next ];
        require(next != pre.cpu_num);
    }
}

transition!{
    fetch_node_next(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        have nexts >= [ cpu => let next ];
        require(next != pre.cpu_num);

        remove node_states -= [ cpu => NodeState::NextLoopEnd ];
        add node_states += [ cpu => NodeState::FetchedNodeNext(next) ];
    }
}

property!{
    pre_release_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        have node_states >= [ cpu => let NodeState::FetchedNodeNext(next) ];
        have nexts >= [ cpu => let _next ];
        // assert(next == _next);
    }
}

transition!{
    release_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        remove node_states -= [ cpu => let NodeState::FetchedNodeNext(next) ];
        add node_states += [ cpu => NodeState::Void ];

        remove busy_flags -= [ next => true ];
        add busy_flags += [ next => false ];

        update head = pre.head + 1;
        update in_queues = pre.in_queues.insert(cpu, false);
    }
}

#[inductive(initialize)]
fn initialize_inductive(post: Self, cpu_num: CpuId) {}

#[inductive(acquire_start)]
fn acquire_start_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(FAS_global_tail)]
fn FAS_global_tail_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };

        assert forall |_cpu: CpuId| valid_cpu(pre.cpu_num, _cpu) implies {
            post.in_queues[_cpu] ==> post.rel_queue().contains(_cpu)
        } by {
            if _cpu != cpu {
                assert(pre.in_queues[_cpu] ==> pre.rel_queue().contains(_cpu));
                assert(pre.rel_queue().is_prefix_of(post.rel_queue()));
            } else {
                assert(post.in_queues[cpu]);
                assert(post.rel_queue().last() == cpu);
            }
        }
    };

    assert(post.inv_node_in_queue()) by {
        assert(pre.node_states[cpu].is_Initialized());
        assert(!pre.rel_queue().contains(cpu));
        assert(post.node_states[cpu].is_FetchedGlobalTail());
        assert(post.rel_queue().contains(cpu)) by {
            assert(post.rel_queue() =~= pre.rel_queue().push(cpu));
            assert(post.rel_queue().last() == cpu);
        };
        assert forall |_cpu| _cpu != cpu && #[trigger] valid_cpu(pre.cpu_num, _cpu) implies {
            #[trigger] post.rel_queue().contains(_cpu) <==> post.node_states[_cpu].in_queue()
        } by {
            assert(pre.node_states[_cpu] =~= post.node_states[_cpu]);
            assert(pre.rel_queue().contains(_cpu) <==> post.rel_queue().contains(_cpu)) by {
                assert(post.rel_queue() =~= pre.rel_queue().push(cpu));
                assert(post.rel_queue().last() == cpu);
                if pre.rel_queue().contains(_cpu) {
                    assert(pre.rel_queue().is_prefix_of(post.rel_queue()));
                }
            };
        };
    }

    assert(post.inv_queue_no_duplicates()) by {
        assert(pre.rel_queue().push(cpu) =~= post.rel_queue());
    }
}

#[inductive(enter_busy_loop)]
fn enter_busy_loop_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };

    assert(post.inv_nexts_no_duplicates()) by {
        let prev = pre.node_states[cpu].get_prev();
        assert(pre.nexts[prev] == pre.cpu_num);
    };
}

#[inductive(busy_loop_end)]
fn busy_loop_end_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(acquire_end)]
fn acquire_end_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(release_start)]
fn release_start_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(CAS_global_tail)]
fn CAS_global_tail_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };

    assert(post.inv_node_in_queue()) by {
        assert(pre.rel_queue().drop_first() =~= post.rel_queue());
        assert(pre.node_states[cpu].is_ReleaseStart());
        assert(pre.rel_queue().contains(cpu));
        assert(post.node_states[cpu].is_Void());
        assert(!post.rel_queue().contains(cpu));
        assert forall |_cpu| _cpu != cpu && #[trigger] valid_cpu(pre.cpu_num, _cpu) implies {
            #[trigger] post.rel_queue().contains(_cpu) <==> post.node_states[_cpu].in_queue()
        } by {
            assert(pre.node_states[_cpu] =~= post.node_states[_cpu]);
            assert(pre.rel_queue().contains(_cpu) <==> post.rel_queue().contains(_cpu)) by {
                assert(pre.rel_queue().first() == cpu);
                assert(post.rel_queue() =~= pre.rel_queue().drop_first());
                if pre.rel_queue().contains(_cpu) {
                    assert(post.rel_queue().is_suffix_of(pre.rel_queue()));
                    assert(pre.rel_queue().first() != _cpu);
                    assert(exists |i| 1 <= i < pre.rel_queue().len() && pre.rel_queue()[i] == _cpu);
                    assert(pre.rel_queue().subrange(1, pre.rel_queue().len() as int).contains(_cpu)) by {
                        assert forall |i| 1 <= i < pre.rel_queue().len() implies {
                            pre.rel_queue().subrange(1, pre.rel_queue().len() as int).contains(#[trigger] pre.rel_queue()[i])
                        } by {
                            assert(pre.rel_queue().subrange(1, pre.rel_queue().len() as int)[i - 1] == pre.rel_queue()[i]);
                        };
                    };
                }
            };
        };
    }
}

#[inductive(enter_next_loop)]
fn enter_next_loop_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(next_loop_end)]
fn next_loop_end_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(fetch_node_next)]
fn fetch_node_next_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };
    };
}

#[inductive(release_end)]
fn release_end_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(post.wf_queue()) by {
        assert forall |i: int| 0 <= i < pre.queue.len() implies {
            post.queue_slot_valid(i)
        } by {
            assert(pre.queue_slot_valid(i));
            assert(pre.queue[i] == post.queue[i]);
        };

        assert forall |_cpu: CpuId| valid_cpu(pre.cpu_num, _cpu) implies {
            post.in_queues[_cpu] ==> post.rel_queue().contains(_cpu)
        } by {
            assert(pre.rel_queue().drop_first() == post.rel_queue());
            assert(pre.rel_queue().first() == cpu);
            if _cpu != cpu {
                assert(pre.in_queues[_cpu] == post.in_queues[_cpu]);
                if pre.in_queues[_cpu] {
                    assert(pre.indexs[_cpu] == post.indexs[_cpu]);
                    assert(pre.indexs[_cpu] > pre.head) by {
                        assert(pre.head <= pre.indexs[_cpu] < pre.tail);
                    };
                    assert(pre.rel_queue()[pre.indexs[_cpu] - pre.head] == _cpu);
                    assert(post.rel_queue()[post.indexs[_cpu] - post.head] == _cpu);
                }
            } else {
                assert(!post.in_queues[cpu]);
            }
        }
    };

    assert(post.inv_node_in_queue()) by {
        assert(pre.rel_queue().drop_first() =~= post.rel_queue());
        assert(pre.node_states[cpu].is_FetchedNodeNext());
        assert(pre.rel_queue().contains(cpu));
        assert(post.node_states[cpu].is_Void());
        assert(!post.rel_queue().contains(cpu));
        assert forall |_cpu| _cpu != cpu && #[trigger] valid_cpu(pre.cpu_num, _cpu) implies {
            #[trigger] post.rel_queue().contains(_cpu) <==> post.node_states[_cpu].in_queue()
        } by {
            assert(pre.node_states[_cpu] =~= post.node_states[_cpu]);
            assert(pre.rel_queue().contains(_cpu) <==> post.rel_queue().contains(_cpu)) by {
                assert(pre.rel_queue().first() == cpu);
                assert(post.rel_queue() =~= pre.rel_queue().drop_first());
                if pre.rel_queue().contains(_cpu) {
                    assert(post.rel_queue().is_suffix_of(pre.rel_queue()));
                    assert(pre.rel_queue().first() != _cpu);
                    assert(exists |i| 1 <= i < pre.rel_queue().len() && pre.rel_queue()[i] == _cpu);
                    assert(pre.rel_queue().subrange(1, pre.rel_queue().len() as int).contains(_cpu)) by {
                        assert forall |i| 1 <= i < pre.rel_queue().len() implies {
                            pre.rel_queue().subrange(1, pre.rel_queue().len() as int).contains(#[trigger] pre.rel_queue()[i])
                        } by {
                            assert(pre.rel_queue().subrange(1, pre.rel_queue().len() as int)[i - 1] == pre.rel_queue()[i]);
                        };
                    };
                }
            };
        };
    }
}

}

}

}