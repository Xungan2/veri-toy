use builtin::*;
use builtin_macros::*;
use vstd::*;
use vstd::map::*;

use state_machines_macros::case_on_init;
use state_machines_macros::case_on_next;
// use state_machines_macros::case_on_next_strong;

use super::{
    range_spec, atomic_spec,
    range_spec::RangeLockSpec,
    atomic_spec::AtomicSpec,
};

verus!{

#[cfg(verus_keep_ghost)]
type CpuId = nat;

#[cfg(verus_keep_ghost)]
type StateC<T> = RangeLockSpec::State<T>;
#[cfg(verus_keep_ghost)]
type StateA = AtomicSpec::State;

pub open spec fn state_trans(s: range_spec::RangeState) -> atomic_spec::RangeState {
    match s {
        range_spec::RangeState::Empty => atomic_spec::RangeState::Empty,
        range_spec::RangeState::Creating(_, _, _) => atomic_spec::RangeState::Empty,
        range_spec::RangeState::Hold(l, r) => atomic_spec::RangeState::Hold(l, r),
        range_spec::RangeState::Destroying(_, _, _) => atomic_spec::RangeState::Empty,
    }
}

spec fn interp<T>(s: StateC<T>) -> StateA {
    StateA {
        cpu_num: s.cpu_num,
        size: s.size,
        ranges: Map::new(
            |cpu: CpuId| StateA::valid_cpu(s.cpu_num, cpu),
            |cpu: CpuId| state_trans(s.ranges[cpu]),
        ),
    }
}

proof fn init_refines_init<T>(post: StateC<T>) {
    requires(post.invariant() && StateC::init(post));
    ensures(StateA::init(interp(post)));
    case_on_init!{post, RangeLockSpec::<T> => {
        initialize(cpu_num, size, init_ts, user_inv) => {
            let new_map = Map::new(
                |cpu: CpuId| StateA::valid_cpu(post.cpu_num, cpu),
                |cpu: CpuId| atomic_spec::RangeState::Empty,
            );
            assert(interp(post).ranges =~= new_map);

            AtomicSpec::show::initialize(interp(post), cpu_num, size);
        }
    }}
}

// One question remaining:
//  If I map 'range_release' to 'release', which property the refinement will preserve?
proof fn next_refines_next<T>(pre: StateC<T>, post: StateC<T>) {
    requires({
        &&& pre.invariant()
        &&& post.invariant()
        &&& interp(pre).invariant()
        &&& StateC::next(pre, post)
    });
    ensures(StateA::next(interp(pre), interp(post)));
    case_on_next!{pre, post, RangeLockSpec::<T> => {
        
        range_acquire_start(cpu, l, r) => {
            assert_maps_equal!(interp(pre).ranges, interp(post).ranges);
            AtomicSpec::show::no_op(interp(pre), interp(post));
        }

        pos_acquire(cpu, p) => {
            assert_maps_equal!(interp(pre).ranges, interp(post).ranges);
            AtomicSpec::show::no_op(interp(pre), interp(post));
        }

        range_hold(cpu) => {
            let l = post.ranges[cpu].get_Hold_0();
            let r = post.ranges[cpu].get_Hold_1();
            let new_range = atomic_spec::RangeState::Hold(l, r);
            assert(interp(pre).ranges.insert(cpu, new_range) =~= interp(post).ranges);

            assert(forall |_cpu| #![auto] _cpu != cpu && post.ranges.contains_key(_cpu) ==>
                post.ranges[cpu].no_overlap(&post.ranges[_cpu])
            );
            assert forall |_cpu| _cpu != cpu && #[trigger] interp(post).ranges.contains_key(_cpu) implies {
                new_range.no_overlap(&interp(post).ranges[_cpu])
            } by {
                assert(state_trans(post.ranges[cpu]) =~= new_range);
                assert(state_trans(post.ranges[_cpu]) =~= interp(post).ranges[_cpu]);
                assert(post.ranges[cpu].no_overlap(&post.ranges[_cpu]));
            };
            assert(interp(pre).no_overlap(&new_range));
            
            AtomicSpec::show::acquire(interp(pre), interp(post), cpu, l, r);
        }
        
        range_release_start(cpu) => {
            let new_range = atomic_spec::RangeState::Empty;
            assert(interp(pre).ranges.insert(cpu, new_range) =~= interp(post).ranges);
            AtomicSpec::show::release(interp(pre), interp(post), cpu);
        }

        pos_release(cpu, p, perm) => {
            assert_maps_equal!(interp(pre).ranges, interp(post).ranges);
            AtomicSpec::show::no_op(interp(pre), interp(post));
        }

        range_release(cpu) => {
            assert_maps_equal!(interp(pre).ranges, interp(post).ranges);
            AtomicSpec::show::no_op(interp(pre), interp(post));
        }

    }}
}

}