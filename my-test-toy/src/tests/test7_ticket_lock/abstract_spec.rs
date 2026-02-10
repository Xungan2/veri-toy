use builtin::*;
use state_machines_macros::state_machine;
use vstd::*;

state_machine!{

AbstractSpec {

fields {
    // FIFO queue
    // pub queue: Seq<tid>,
    pub head: nat,
    pub tail: nat,

    // If ‘locked' is true, the waiter that 'head' points to 
    // is holding the lock.
    pub locked: bool,  
}

#[invariant]
pub fn inv(&self) -> bool {
    &&& self.head <= self.tail
    &&& self.head == self.tail ==> self.locked == false
}

init!{
    initialize() {
        // init queue = Seq::empty();
        init head = 0;
        init tail = 0;
        init locked = false;
    }
}

transition!{
    waiter_enqueue() {
        update tail = pre.tail + 1;        
    }
}

transition!{
    lock_hold() {
        require(pre.locked == false);
        require(pre.head < pre.tail);
        
        update locked = true;
    }
}

transition!{
    holder_dequeue() {
        require(pre.locked == true);
        require(pre.head < pre.tail);

        update locked = false;

        update head = pre.head + 1;
    }
}

#[inductive(initialize)]
fn initialize_inductive(post: Self) {}

#[inductive(waiter_enqueue)]
fn waiter_enqueue_inductive(pre: Self, post: Self) {}

#[inductive(lock_hold)]
fn lock_hold_inductive(pre: Self, post: Self) {}

#[inductive(holder_dequeue)]
fn holder_dequeue_inductive(pre: Self, post: Self) {}

}

}