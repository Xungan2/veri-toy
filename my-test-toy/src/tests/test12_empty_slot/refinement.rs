use builtin::*;
use builtin_macros::*;
use vstd::*;
use vstd::map::*;

use state_machines_macros::case_on_init;
use state_machines_macros::case_on_next;
// use state_machines_macros::case_on_next_strong;

use super::common::*;
use super::{
    spec_l::LowLevelSpec,
    spec_h::HighLevelSpec,
};

verus!{

type StateC = LowLevelSpec::State;
type StateA = HighLevelSpec::State;

pub open spec fn interp(s: StateC) -> StateA {
    StateA {
        size: s.size,
        slots: Map::new(
            |p| valid_slot(s.size, p),
            |p| if s.slots.contains_key(p) { s.slots[p] } else { SlotState::Empty },
        ),
        range: s.range,
    }
}

pub proof fn init_refines_init(post: StateC) {
    requires(post.invariant() && StateC::init(post));
    ensures(StateA::init(interp(post)));
    case_on_init!{post, LowLevelSpec => {
        initialize(size) => {
            assert(post.slots =~= Map::empty());
            assert(interp(post).slots =~= Map::new(
                |p| valid_slot(size, p),
                |p| SlotState::Empty,
            ));

            HighLevelSpec::show::initialize(interp(post), size);
        }
    }}
}

proof fn next_refines_next(pre: StateC, post: StateC) {
    requires({
        &&& pre.invariant()
        &&& post.invariant()
        &&& interp(pre).invariant()
        &&& StateC::next(pre, post)
    });
    ensures(StateA::next(interp(pre), interp(post)));
    case_on_next!{pre, post, LowLevelSpec => {
        
        range_create_start(l, r) => {
            HighLevelSpec::show::range_create_start(interp(pre), interp(post), l, r);
        }

        slot_acquire(p) => {
            assert(interp(post).slots =~= interp(pre).slots.insert(p, SlotState::Locked));
            HighLevelSpec::show::slot_acquire(interp(pre), interp(post), p);
        }

        range_hold() => {
            HighLevelSpec::show::range_hold(interp(pre), interp(post));
        }

    }}
}

}