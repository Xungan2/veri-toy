use builtin::*;
use builtin_macros::*;
use state_machines_macros::tokenized_state_machine;
use vstd::prelude::*;

verus! {

tokenized_state_machine!{

#[cfg_attr(verus_keep_ghost, verifier::reject_recursive_types(T))]
TicketLockSpec<T> {

fields {
    #[sharding(constant)]
    pub user_inv: Set<T>,

    #[sharding(variable)]
    pub t: nat,

    #[sharding(variable)]
    pub n: nat,

    #[sharding(storage_option)]
    pub storage: Option<T>,

    /// We use 'guard' to guarantee that 
    /// only the holder can release the lock.
    #[sharding(option)]
    pub guard: Option<()>, // Auxiliary

    /// We use 'waiting_list' to guarantee that 
    /// 'hold' transition can only be performed after a 'inc_t' transition.
    #[sharding(set)]
    pub waiting_list: Set<nat>, // Auxiliary
}

#[invariant]
pub fn inv_user(&self) -> bool {
    self.storage.is_Some() ==>
        self.user_inv.contains(self.storage.get_Some_0())
}

#[invariant]
pub fn inv_t_equal_or_greater_than_n(&self) -> bool {
    self.t >= self.n
}

#[invariant]
pub fn inv_guard(&self) -> bool {
    &&& self.storage.is_None() <==> self.guard.is_Some()
    &&& self.t == self.n ==> self.guard.is_None()
}

#[invariant]
pub fn inv_waiting_list(&self) -> bool {
    if self.t > self.n {
        forall |i: nat| self.waiting_list.contains(i) <==> {
            ||| self.n < i < self.t
            ||| i == self.n && self.guard.is_None()
        }
    } else if self.t == self.n {
        self.waiting_list =~= Set::empty()
    } else { true }
}

init!{
    initialize(init_t: T, user_inv: Set<T>) {
        require(user_inv.contains(init_t));
        init user_inv = user_inv;
        init t = 0;
        init n = 0;
        init storage = Option::Some(init_t);
        init guard = None;
        init waiting_list = Set::empty();
    }
}

transition!{
    inc_t() {
        update t = pre.t + 1;

        add waiting_list += set { pre.t };
    }
}

property!{
    loop_end(ticket: nat) {
        require(pre.n == ticket);
    }
}

transition!{
    hold() {
        remove waiting_list -= set { pre.n };

        add guard += Some(());
        
        birds_eye let tok = pre.storage.get_Some_0();
        withdraw storage -= Some(tok);
        assert(pre.user_inv.contains(tok));
    }
}

transition!{
    inc_n(tok: T) {
        require(pre.user_inv.contains(tok));
        remove guard -= Some(()); 
        
        update n = pre.n + 1;

        deposit storage += Some(tok);
    }
}

#[inductive(initialize)]
fn initialize_inductive(post: Self, init_t: T, user_inv: Set<T>) {}

#[inductive(inc_t)]
fn inc_t_inductive(pre: Self, post: Self) {}

#[inductive(hold)]
fn hold_inductive(pre: Self, post: Self) {}

#[inductive(inc_n)]
fn inc_n_inductive(pre: Self, post: Self, tok: T) {}

}

}

}