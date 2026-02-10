use builtin::*;
use builtin_macros::*;
use vstd::{
    atomic_ghost::AtomicU64,
    atomic_with_ghost,
    cell::{PCell, PointsTo},
    prelude::*,
};

use super::concrete_spec::TicketLockSpec;

verus! {

pub const MAX_NUM: u64 = 0xffff_ffff_ffff_fff0;

#[verus::trusted]
#[verifier(external_body)]  /* vattr */
pub fn warn_with_ticket_too_big() {
    panic!("WARNING: n exceeds the maximum value.");
}

struct_with_invariants!{

#[verifier::reject_recursive_types(T)]
pub struct TicketLock<T> {
    data: PCell<T>,
    t: AtomicU64<_, TicketLockSpec::t<PointsTo<T>>, _>,
    n: AtomicU64<_, TicketLockSpec::n<PointsTo<T>>, _>,
    instance: Tracked<TicketLockSpec::Instance<PointsTo<T>>>,
    user_inv: Ghost<Set<T>>,
}

pub closed spec fn wf(&self) -> bool {

    predicate {
        &&& self.t.well_formed() && self.t.constant() == self.instance
        &&& self.n.well_formed() && self.n.constant() == self.instance
        &&& forall |perm: PointsTo<T>| #[trigger] self.instance@.user_inv().contains(perm) <==> (
            equal(perm@.pcell, self.data.id()) && perm@.value.is_Some()
                    && self.user_inv@.contains(perm@.value.get_Some_0())
        )
    }

    invariant on t with (instance) is (x: u64, g: TicketLockSpec::t<PointsTo<T>>) {
        &&& g.instance_id() == instance@.id()
        &&& g.value() == x
        &&& g.value() <= MAX_NUM
    }

    invariant on n with (instance) is (x: u64, g: TicketLockSpec::n<PointsTo<T>>) {
        &&& g.instance_id() == instance@.id()
        &&& g.value() == x
        &&& g.value() <= MAX_NUM
    }

}

}

#[verifier::reject_recursive_types(T)]
pub struct Guard<T> {
    tracked perm: Tracked<PointsTo<T>>,
    tracked handle: Tracked<TicketLockSpec::guard<PointsTo<T>>>,
    ticket: u64,
}

impl<T> TicketLock<T> {

    pub closed spec fn inv(&self, t: T) -> bool {
        self.user_inv@.contains(t)
    }

    pub closed spec fn wf_guard(&self, guard: &Guard<T>) -> bool {
        &&& guard.perm@@.pcell == self.data.id()
        &&& guard.perm@@.value.is_None()
        &&& guard.handle@.instance_id() == self.instance@.id()
    }

    pub fn new(init_val: T, inv: Ghost<spec_fn(T) -> bool>) -> (res: Self) 
        requires
            inv@(init_val),
        ensures
            res.wf(),
            forall|v: T| res.inv(v) == inv@(v),
    {
        let (data, Tracked(mut perm)) = PCell::new(init_val);

        let tracked inst;
        let tracked tok_t;
        let tracked tok_n;
        let ghost val_inv = Set::new(inv@);
        let ghost perm_inv = Set::new(
            |perm: PointsTo<T>|
                {
                    &&& equal(perm@.pcell, data.id())
                    &&& perm@.value.is_Some()
                    &&& val_inv.contains(perm@.value.get_Some_0())
                },
        );
        proof {
            let tracked (
                Tracked(inst0),
                Tracked(tok_t0),
                Tracked(tok_n0),
                _,
                _,
            ) = TicketLockSpec::Instance::initialize(perm, perm_inv, Some(perm));
            inst = inst0;
            tok_t = tok_t0;
            tok_n = tok_n0;
        }
        let tracked_inst: Tracked<TicketLockSpec::Instance<PointsTo<T>>> = Tracked(inst.clone());

        let atomic_t = AtomicU64::new(
            Ghost(tracked_inst),
            0,
            Tracked(tok_t),
        );
        let atomic_n = AtomicU64::new(
            Ghost(tracked_inst),
            0,
            Tracked(tok_n),
        );

        Self {
            data,
            t: atomic_t,
            n: atomic_n,
            instance: tracked_inst,
            user_inv: Ghost(val_inv),
        }
    }

    pub fn acquire(&self) -> (res: (T, Guard<T>))
        requires
            self.wf(),
        ensures
            self.wf_guard(&res.1),
            self.inv(res.0),
    {
        loop 
            invariant
                self.wf(),
        {
            // Here is needed to handle the overflow.
            let cur_t = atomic_with_ghost!{self.t => load(); ghost g => {}};
            if cur_t >= MAX_NUM { continue; }

            assert(cur_t < MAX_NUM);
            let tracked mut tok: Option<TicketLockSpec::waiting_list<PointsTo<T>>> = None;
            let res = atomic_with_ghost!{
                self.t => compare_exchange(cur_t, cur_t + 1);
                returning res;
                ghost g => {
                    if res.is_Ok() {
                        tok = Some(self.instance.borrow().inc_t(&mut g));
                    }
                }
            };
            match res {
                Result::Ok(_) => {
                    let my_t = cur_t;
                    let tracked mut tok = match tok { Some(t) => t, None => proof_from_false() };

                    let mut cur_n = u64::MAX;
                    while cur_n != my_t
                        invariant
                            self.wf(),
                    {
                        cur_n = atomic_with_ghost!{
                            self.n => load();
                            returning res;
                            ghost g => {} 
                        };
                    }

                    let tracked mut handle: TicketLockSpec::guard<PointsTo<T>>;
                    let tracked mut perm: PointsTo<T>;
                    atomic_with_ghost!{
                        self.n => no_op();
                        update prev -> next;
                        ghost g => {
                            assert(prev == my_t) by { admit() }; // How to prove this? It's an obstacle due to Verus syntax.
                            self.instance.borrow().loop_end(my_t as nat, &g);
                            let tracked (_, Tracked(perm0), Tracked(handle0)) = self.instance.borrow().hold(&g, tok);
                            handle = handle0;
                            perm = perm0;
                        }
                    };
                    let t = self.data.take(Tracked(&mut perm));
                    return (t, Guard { perm: Tracked(perm), handle: Tracked(handle), ticket: my_t })
                },
                _ => ()
            }            
        }
    }

    pub fn release(&self, val: T, guard: Guard<T>)
        requires
            self.wf(),
            self.wf_guard(&guard),
            self.inv(val),
        ensures
    {
        let Guard { perm, handle, ticket } = guard;
        let tracked mut perm = perm.get();
        self.data.put(Tracked(&mut perm), val);
        let tracked handle = handle.get();

        if ticket >= MAX_NUM { 
            warn_with_ticket_too_big();
            return; // Unreachable
        };

        let _ = atomic_with_ghost!{
            self.n => compare_exchange(ticket, ticket + 1);
            returning res;
            ghost g => {
                if res.is_Ok() {
                    self.instance.borrow().inc_n(perm, &mut g, perm, handle);
                }
            }
        };
    }

}

}