use builtin::*;
use builtin_macros::*;
use state_machines_macros::tokenized_state_machine;
use vstd::prelude::*;

verus! {

type CpuId = nat;

#[is_variant]
pub enum RangeState {
    Empty,
    Creating(nat, nat, nat),
    Hold(nat, nat),
    Destroying(nat, nat, nat),
}

impl RangeState {
    pub open spec fn inv(&self) -> bool {
        match *self {
            Self::Empty => true,
            Self::Creating(l, r, cur_p) => 
                l < r && l <= cur_p <= r,
            Self::Hold(l, r) => l < r,
            Self::Destroying(l, r, cur_p) =>
                l < r && l <= cur_p <= r,
        }
    }

    pub open spec fn pos_is_held(&self, p: nat) -> bool {
        match *self {
            Self::Empty => false,
            Self::Creating(l, r, cur_p) => l <= p < cur_p,
            Self::Hold(l, r) => l <= p < r,
            Self::Destroying(l, r, cur_p) => l <= p < cur_p,
        }
    }

    pub open spec fn pos_is_not_held(&self, p: nat) -> bool {
        !self.pos_is_held(p)
    }

    pub open spec fn no_overlap(&self, range: &RangeState) -> bool {
        match *self {
            Self::Empty => true,
            Self::Creating(l1, _, r1) | Self::Hold(l1, r1) | Self::Destroying(l1, _, r1) => {
                match *range {
                    Self::Empty => true,
                    Self::Creating(l2, _, r2) | Self::Hold(l2, r2) | Self::Destroying(l2, _, r2) =>
                        l1 == r1 || l2 == r2 || r1 <= l2 || r2 <= l1,
                }
            },
        }
    }
}

tokenized_state_machine!{

#[cfg_attr(verus_keep_ghost, verifier::reject_recursive_types(T))]
RangeLockSpec<T> {

fields {
    #[sharding(constant)]
    pub cpu_num: nat,

    #[sharding(constant)]
    pub user_inv: Set<T>,

    #[sharding(constant)]
    pub size: nat,

    #[sharding(storage_map)]
    pub storage: Map<nat, T>,

    #[sharding(map)]
    pub ranges: Map<CpuId, RangeState>,

    #[sharding(map)]
    pub slot_locked: Map<nat, bool>,
}

pub open spec fn valid_cpu(cpu_num: CpuId, cpu: CpuId) -> bool {
    0 <= cpu < cpu_num
}

pub open spec fn valid_pos(size: nat, p: nat) -> bool {
    0 <= p < size
}

pub open spec fn valid_range(size: nat, l: nat, r: nat) -> bool {
    0 <= l < r <= size
}

#[invariant]
pub fn inv_user(&self) -> bool {
    forall |i: nat| #![auto] self.storage.contains_key(i) ==>
        self.user_inv.contains(self.storage[i])
}

#[invariant]
pub fn inv_ranges(&self) -> bool {
    // Key domain of 'ranges' is valid.
    &&& forall |cpu: CpuId| #![auto]
        Self::valid_cpu(self.cpu_num, cpu) <==> self.ranges.contains_key(cpu) 
    
    // If a cpu is creating or holding or destroying a range lock, then the range is valid.
    &&& forall |cpu: CpuId| #![auto] self.ranges.contains_key(cpu) ==> {
        &&& self.ranges[cpu].inv()
        &&& match self.ranges[cpu] {
            RangeState::Empty => true,
            RangeState::Creating(l, r, cur_p) => Self::valid_range(self.size, l, r),
            RangeState::Hold(l, r) => Self::valid_range(self.size, l, r),
            RangeState::Destroying(l, r, cur_p) => Self::valid_range(self.size, l, r),
        }
    }

    // There are no two overlapping ranges.
    &&& forall |cpu1: CpuId, cpu2: CpuId| 
        cpu1 != cpu2 && self.ranges.contains_key(cpu1) && self.ranges.contains_key(cpu2) ==>
            self.ranges[cpu1].no_overlap(&self.ranges[cpu2])
}

#[invariant]
pub fn inv_storage(&self) -> bool {
    // Key domain of 'storage' is valid.
    &&& forall |i: nat| #![auto] self.storage.contains_key(i) ==>
        Self::valid_pos(self.size, i)

    // If a permission of a slot 'i' contained in 'storage', iif:
    //  1. 'i' is a valid position
    //  2. 'slot_locked[i]' is false, which implies the slot is free.
    &&& forall |i: nat| #![auto] self.storage.contains_key(i) <==> {
        &&& Self::valid_pos(self.size, i)
        &&& self.slot_locked[i] == false
    }
}

#[invariant]
pub fn inv_slot_locked(&self) -> bool {
    // Key domain of 'slot_locked' is valid
    &&& forall |i: nat| #![auto] 
        self.slot_locked.contains_key(i) <==> Self::valid_pos(self.size, i)
    
    &&& forall |i: nat| #![auto] self.slot_locked.contains_key(i) ==> {
        self.slot_locked[i] == false <==> 
            forall |cpu: CpuId| self.ranges.contains_key(cpu) ==> 
                #[trigger] self.ranges[cpu].pos_is_not_held(i)
    }
}

// We have relations between 'storage' and 'slot_locked', 
// and between 'slot_locked' and 'ranges'. 
// So we can get the following lemma.
pub proof fn lemma_storage_relates_to_ranges(&self, i: nat)
    requires
        self.invariant(),
        self.storage.contains_key(i),
    ensures
        forall |cpu: CpuId| self.ranges.contains_key(cpu) ==>
            #[trigger] self.ranges[cpu].pos_is_not_held(i),
{
    assert(self.slot_locked[i] == false);
}

init!{
    initialize(cpu_num: nat, size: nat, init_ts: Map<nat, T>, user_inv: Set<T>) {
        require(cpu_num > 0);
        require(size > 0);
        require(forall |i: nat| #![auto] init_ts.contains_key(i) <==> Self::valid_pos(size, i));
        require(forall |i: nat| #![auto] init_ts.contains_key(i) ==> user_inv.contains(init_ts[i]));

        init cpu_num = cpu_num;
        init user_inv = user_inv;
        init size = size;
        init storage = init_ts;
        init ranges = Map::new(
            |cpu| Self::valid_cpu(cpu_num, cpu),
            |cpu| RangeState::Empty,
        );
        init slot_locked = Map::new(
            |i| Self::valid_pos(size, i),
            |i| false,
        );
    }
}

transition!{
    range_acquire_start(cpu: CpuId, l: nat, r: nat) {
        require(Self::valid_cpu(pre.cpu_num, cpu));
        require(Self::valid_range(pre.size, l, r));

        remove ranges -= [ cpu => RangeState::Empty ];
        add ranges += [ cpu => RangeState::Creating(l, r, l) ];
    }
}

transition!{
    pos_acquire(cpu: CpuId, p: nat) {
        require(Self::valid_cpu(pre.cpu_num, cpu));
        require(Self::valid_pos(pre.size, p));

        remove slot_locked -= [ p => false ];
        add slot_locked += [ p => true ];

        remove ranges -= [ cpu => let RangeState::Creating(l, r, cur_p) ];
        require(p == cur_p && p < r);
        add ranges += [ cpu => RangeState::Creating(l, r, p + 1) ];

        withdraw storage -= [ p => let perm ];
    }
}

transition!{
    range_hold(cpu: CpuId) {
        require(Self::valid_cpu(pre.cpu_num, cpu));
        remove ranges -= [ cpu => let RangeState::Creating(l, r, cur_p) ];
        require(cur_p == r);
        add ranges += [ cpu => RangeState::Hold(l, r) ];
    }
}

transition!{
    range_release_start(cpu: CpuId) {
        require(Self::valid_cpu(pre.cpu_num, cpu));
        
        remove ranges -= [ cpu => let RangeState::Hold(l, r) ];
        add ranges += [ cpu => RangeState::Destroying(l, r, r) ];
    }
}

transition!{
    pos_release(cpu: CpuId, p: nat, perm: T) {
        require(Self::valid_cpu(pre.cpu_num, cpu));
        require(Self::valid_pos(pre.size, p));
        require(pre.user_inv.contains(perm));

        remove slot_locked -= [ p => true ];
        add slot_locked += [ p => false ];

        remove ranges -= [ cpu => let RangeState::Destroying(l, r, cur_p) ];
        require(cur_p == p + 1 && p >= l);
        add ranges += [ cpu => RangeState::Destroying(l, r, p) ];

        deposit storage += [ p => perm ];
    }
}

transition!{
    range_release(cpu: CpuId) {
        require(Self::valid_cpu(pre.cpu_num, cpu));

        remove ranges -= [ cpu => let RangeState::Destroying(l, r, cur_p) ];
        require(cur_p == l);
        add ranges += [ cpu => RangeState::Empty ];
    }
}

#[inductive(initialize)]
fn initialize_inductive(post: Self, cpu_num: nat, size: nat, init_ts: Map<nat, T>, user_inv: Set<T>) {}

#[inductive(range_acquire_start)]
fn range_acquire_start_inductive(pre: Self, post: Self, cpu: CpuId, l: nat, r: nat) {
    assert(pre.slot_locked =~= post.slot_locked);
    assert(pre.ranges.contains_key(cpu) && pre.ranges[cpu] =~= RangeState::Empty);
    assert(pre.ranges.insert(cpu, RangeState::Creating(l, r, l)) =~= post.ranges);
}

#[inductive(pos_acquire)]
fn pos_acquire_inductive(pre: Self, post: Self, cpu: CpuId, p: nat) {
    assert(pre.slot_locked[p] == false);
    assert(pre.slot_locked.insert(p, true) =~= post.slot_locked);
    
    let l = pre.ranges[cpu].get_Creating_0();
    let r = pre.ranges[cpu].get_Creating_1();
    let cur_p = pre.ranges[cpu].get_Creating_2();
    assert(cur_p == p && cur_p < r);
    assert(pre.ranges.insert(cpu, RangeState::Creating(l, r, cur_p + 1)) =~= post.ranges);

    assert(forall |cpu: CpuId| pre.ranges.contains_key(cpu) ==> 
        #[trigger] pre.ranges[cpu].pos_is_not_held(p)
    );
    assert(!post.ranges[cpu].pos_is_not_held(p));
    assert(!(forall |cpu: CpuId| post.ranges.contains_key(cpu) ==> 
        #[trigger] post.ranges[cpu].pos_is_not_held(p)
    ));
    assert forall |i: nat| post.slot_locked.contains_key(i) implies {
        #[trigger] post.slot_locked[i] == false <==>
            forall |cpu: CpuId| post.ranges.contains_key(cpu) ==> 
                #[trigger] post.ranges[cpu].pos_is_not_held(i)
    } by {
        if i != p {
            assert(pre.slot_locked[i] == post.slot_locked[i]);
            assert(forall |cpu: CpuId| #![auto] post.ranges.contains_key(cpu) ==> {
                pre.ranges[cpu].pos_is_not_held(i) <==> 
                post.ranges[cpu].pos_is_not_held(i)
            });
        }
    };

    assert forall |_cpu: CpuId| _cpu != cpu && #[trigger] post.ranges.contains_key(_cpu) implies {
        post.ranges[cpu].no_overlap(&post.ranges[_cpu])
    } by {
        assert(pre.ranges[cpu].no_overlap(&pre.ranges[_cpu]));
        assert(post.ranges[_cpu].pos_is_not_held(p));
        match post.ranges[_cpu] {
            RangeState::Empty => (),
            RangeState::Creating(l2, _, r2) | RangeState::Hold(l2, r2) | RangeState::Destroying(l2, _, r2) => {
                assert(p < l2 || p >= r2);
            },
        }
    };
}

#[inductive(range_hold)]
fn range_hold_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert(pre.slot_locked =~= post.slot_locked);
    
    let l = pre.ranges[cpu].get_Creating_0();
    let r = pre.ranges[cpu].get_Creating_1();
    assert(pre.ranges[cpu] =~= RangeState::Creating(l, r, r));
    assert(pre.ranges.insert(cpu, RangeState::Hold(l, r)) =~= post.ranges);
    assert(forall |i: nat| #![auto]
        pre.ranges[cpu].pos_is_not_held(i) <==>
        post.ranges[cpu].pos_is_not_held(i)
    );

    assert forall |_cpu: CpuId| _cpu != cpu && #[trigger] post.ranges.contains_key(_cpu) implies {
        post.ranges[cpu].no_overlap(&post.ranges[_cpu])
    } by {
        assert(pre.ranges[cpu].no_overlap(&pre.ranges[_cpu]));
    };
}

#[inductive(range_release_start)]
fn range_release_start_inductive(pre: Self, post: Self, cpu: CpuId) {
    assert forall |_cpu| _cpu != cpu && #[trigger] post.ranges.contains_key(_cpu) implies {
        post.ranges[cpu].no_overlap(&post.ranges[_cpu])
    } by {
        assert(pre.ranges[cpu].no_overlap(&pre.ranges[_cpu]));
    };

    assert(forall |i| #![auto]
        pre.ranges[cpu].pos_is_not_held(i) <==> 
        post.ranges[cpu].pos_is_not_held(i)
    );
}

#[inductive(pos_release)]
fn pos_release_inductive(pre: Self, post: Self, cpu: CpuId, p: nat, perm: T) {
    assert forall |_cpu| _cpu != cpu && #[trigger] post.ranges.contains_key(_cpu) implies {
        post.ranges[cpu].no_overlap(&post.ranges[_cpu])
    } by {
        assert(pre.ranges[cpu].no_overlap(&pre.ranges[_cpu]));
    };
    assert(forall |i| i != p ==> {
        pre.ranges[cpu].pos_is_not_held(i) <==> 
        post.ranges[cpu].pos_is_not_held(i)
    });
    assert forall |_cpu| _cpu != cpu && #[trigger] pre.ranges.contains_key(_cpu) implies {
        pre.ranges[_cpu].pos_is_not_held(p)
    } by {
        assert(pre.ranges[cpu].pos_is_held(p));
        assert(pre.ranges[cpu].no_overlap(&pre.ranges[_cpu]));
    };
}

#[inductive(range_release)]
fn range_release_inductive(pre: Self, post: Self, cpu: CpuId) {}

}

}

}