use builtin_macros::*;
use state_machines_macros::state_machine;
use vstd::*;

verus!{

state_machine!{

AtomicSpec {

fields {
    pub locked: bool,
}

init!{
    initialize() {
        init locked = false;
    }
}

transition!{
    acquire() {
        require(pre.locked == false);
        update locked = true;
    }
}

transition!{
    release() {
        require(pre.locked == true);
        update locked = false;
    }
}

transition!{
    no_op() {}
}

#[inductive(initialize)]
fn initialize_inductive(post: Self) {}

#[inductive(acquire)]
fn acquire_inductive(pre: Self, post: Self) {}

#[inductive(release)]
fn release_inductive(pre: Self, post: Self) {}

#[inductive(no_op)]
fn no_op_inductive(pre: Self, post: Self) {}

}

}

type State = AtomicSpec::State;
type Step = AtomicSpec::Step;

// Axioms

#[verifier::external_body]
pub proof fn axiom_acquire(s1: State, s2: State)
    requires
        s1.invariant(),
        s2.invariant(),
        State::next_by(s1, s2, Step::acquire()),
    ensures
        s1.locked == false,
        s2.locked == true,
{}

#[verifier::external_body]
pub proof fn axiom_release(s1: State, s2: State)
    requires
        s1.invariant(),
        s2.invariant(),
        State::next_by(s1, s2, Step::release()),
    ensures
        s1.locked == true,
        s2.locked == false,
{}

#[verifier::external_body]
pub proof fn axiom_no_op(s1: State, s2: State)
    requires
        s1.invariant(),
        s2.invariant(),
        State::next_by(s1, s2, Step::no_op()),
    ensures
        s1.locked == s2.locked,
{}

// Lemmas

// We prove that any 'release' transition must be behind a 'acquire' transition.
pub proof fn lemma_acquire_release_in_pairs(s1: State, s2: State, s3: State)
    requires
        s1.invariant(),
        s2.invariant(),
        s3.invariant(),
        State::next(s1, s2),
        forall |step: Step| State::next_by(s1, s2, step) ==> {
            &&& !step.is_dummy_to_use_type_params()
            &&& step != Step::no_op()
        },
        State::next_by(s2, s3, Step::release()),
    ensures
        forall |step: Step| State::next_by(s1, s2, step) ==>
            step == Step::acquire()
{
    assert(s2.locked == true) by { axiom_release(s2, s3) };
    assert forall |step: Step| State::next_by(s1, s2, step) implies {
        if step == Step::release() {
            s2.locked == false
        } else { true }
    } by {
        if step == Step::release() { axiom_release(s1, s2) }
    };
}

}