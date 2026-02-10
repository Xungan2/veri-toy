use builtin::*;
use builtin_macros::*;
use vstd::*;

use state_machines_macros::case_on_init;
use state_machines_macros::case_on_next;
// use state_machines_macros::case_on_next_strong;

use super::{
    concrete_spec::TicketLockSpec,
    abstract_spec::AbstractSpec,
};

verus!{

type StateC<T> = TicketLockSpec::State<T>;
type StateA = AbstractSpec::State;

spec fn interp<T>(s: StateC<T>) -> StateA {
    StateA {
        head: s.n,
        tail: s.t,
        locked: s.guard.is_some(),
    }
}

proof fn init_refines_init<T>(post: StateC<T>) {
    requires(post.invariant() && StateC::init(post));
    ensures(StateA::init(interp(post)));
    case_on_init!{post, TicketLockSpec::<T> => {
        initialize(init_t, user_inv) => {
            AbstractSpec::show::initialize(interp(post));
        }
    }}
}

proof fn next_refines_next<T>(pre: StateC<T>, post: StateC<T>) {
    requires({
        &&& pre.invariant()
        &&& post.invariant()
        &&& interp(pre).invariant()
        &&& StateC::next(pre, post)
    });
    ensures(StateA::next(interp(pre), interp(post)));
    case_on_next!{pre, post, TicketLockSpec::<T> => {
        
        inc_t() => {
            AbstractSpec::show::waiter_enqueue(interp(pre), interp(post));
        }

        hold() => {
            AbstractSpec::show::lock_hold(interp(pre), interp(post));
        }

        inc_n(tok) => {
            AbstractSpec::show::holder_dequeue(interp(pre), interp(post));
        }

    }}
}

}