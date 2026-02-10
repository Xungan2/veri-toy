use builtin::*;
use builtin_macros::*;
use state_machines_macros::state_machine;
use vstd::prelude::*;

use super::common::*;

verus!{

state_machine!{

HighLevelSpec {

fields {
    pub size: nat,

    pub slots: Map<nat, SlotState>,

    pub range: RangeState,
}

pub open spec fn is_empty_range(&self, l: nat, r: nat) -> bool {
    forall |p| #![auto] l <= p < r ==> self.slots[p].is_Empty()
}

#[invariant]
pub fn inv_slots(&self) -> bool {
    &&& forall |p| #![auto] self.slots.contains_key(p) <==> valid_slot(self.size, p)
}

#[invariant]
pub fn inv_range(&self) -> bool {
    &&& self.range.inv()
    
    &&& match self.range {
        RangeState::Empty => true,
        RangeState::Creating(l, r, cur_p) => valid_range(self.size, l, r),
        RangeState::Hold(l, r) => valid_range(self.size, l, r),
        RangeState::Destroying(l, r, cur_p) => valid_range(self.size, l, r),
    }

    &&& match self.range {
        RangeState::Empty => true,
        RangeState::Creating(l, _, r) | RangeState::Hold(l, r) | RangeState::Destroying(l, _, r) => { 
            forall |p| #![auto] l <= p < r ==> (self.slots[p].is_Empty() || self.slots[p].is_Locked())
        },
    }
}

init!{
    initialize(size: nat) {
        init size = size;
        init slots = Map::new(
            |p| valid_slot(size, p),
            |p| SlotState::Empty,
        );
        init range = RangeState::Empty;
    }
}

transition!{
    range_create_start(l: nat, r: nat) {
        require(valid_range(pre.size, l, r));

        require(pre.range.is_Empty());
        update range = RangeState::Creating(l, r, l);
    }
}

transition!{
    slot_acquire(p: nat) {
        require(valid_slot(pre.size, p));

        require(pre.slots.contains_key(p));
        require(pre.slots[p].is_Free());
        update slots = pre.slots.insert(p, SlotState::Locked);

        require(pre.range.is_Creating());
        let l = pre.range.get_Creating_0();
        let r = pre.range.get_Creating_1();
        let cur_p = pre.range.get_Creating_2();
        require(cur_p <= p && p < r);
        require(pre.is_empty_range(cur_p, p));
        update range = RangeState::Creating(l, r, p + 1);
    }
}

transition!{
    range_hold() {
        require(pre.range.is_Creating());
        let l = pre.range.get_Creating_0();
        let r = pre.range.get_Creating_1();
        let cur_p = pre.range.get_Creating_2();
        require(pre.is_empty_range(cur_p, r));
        update range = RangeState::Hold(l, r);
    }
}

#[inductive(initialize)]
fn initialize_inductive(post: Self, size: nat) {}

#[inductive(range_create_start)]
fn range_create_start_inductive(pre: Self, post: Self, l: nat, r: nat) {}

#[inductive(slot_acquire)]
fn slot_acquire_inductive(pre: Self, post: Self, p: nat) {
    assert(pre.range.is_Creating());
    let l = pre.range.get_Creating_0();
    let cur_p = pre.range.get_Creating_2();

    assert forall |_p| l <= _p < p + 1 implies {
        post.slots[_p].is_Empty() || post.slots[_p].is_Locked()
    } by {
        if _p < cur_p {
            assert(pre.slots[_p] =~= post.slots[_p]) by { admit() };
            assert(pre.slots[_p].is_Empty() || pre.slots[_p].is_Locked());
        } else if cur_p <= _p < p {
            assert(pre.slots[_p] =~= post.slots[_p]) by { admit() };
            assert(pre.slots[_p].is_Empty());
        } else {
            assert(_p == p);
            assert(post.slots[p].is_Locked());
        }
    };
}

#[inductive(range_hold)]
fn range_hold_inductive(pre: Self, post: Self) {}

}

}

}