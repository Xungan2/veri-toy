use builtin::*;
use builtin_macros::*;
use state_machines_macros::state_machine;
use vstd::prelude::*;

use super::common::*;
use super::utils::*;

verus! {

state_machine!{

FullTreeModel {

fields {
    pub cpu_num: CpuId,

    pub nodes: Map<NodeId, NodeState>,

    pub cursors: Map<CpuId, CursorState>,
}

pub open spec fn is_empty_range(&self, st: NodeId, en: NodeId) -> bool {
    forall |nid| #![auto] st <= nid < en ==> self.nodes[nid].is_Empty()
}

#[invariant]
pub fn inv_nodes(&self) -> bool {
    &&& forall |nid| #![auto] self.nodes.contains_key(nid) <==> NodeHelper::valid_nid(nid)
}

#[invariant]
pub fn inv_cursors(&self) -> bool {
    &&& forall |cpu| #![auto] self.cursors.contains_key(cpu) <==> valid_cpu(self.cpu_num, cpu)

    &&& forall |cpu: CpuId| #![auto] self.cursors.contains_key(cpu) ==> {
        &&& self.cursors[cpu].inv()
        &&& match self.cursors[cpu] {
            CursorState::Empty => true,
            CursorState::Creating(st, en, _) | CursorState::Hold(st, en) | CursorState::Destroying(st, en, _) => {
                0 <= st < en <= NodeHelper::total_size()
            },
        }
    }

    &&& forall |cpu1: CpuId, cpu2: CpuId| 
        cpu1 != cpu2 && self.cursors.contains_key(cpu1) && self.cursors.contains_key(cpu2) ==>
            self.cursors[cpu1].no_overlap(&self.cursors[cpu2])
}

#[invariant]
pub fn inv_cursors_nodes_relation(&self) -> bool {
    &&& forall |cpu| self.cursors.contains_key(cpu) ==> match self.cursors[cpu] {
        CursorState::Empty => true,
        CursorState::Creating(st, _, en) | CursorState::Hold(st, en) | CursorState::Destroying(st, _, en) => {
            forall |nid| st <= nid < en ==> (self.nodes[nid].is_Empty() || self.nodes[nid].is_Locked())
        },
    }
}

init!{
    initialize(cpu_num: CpuId) {
        init cpu_num = cpu_num;
        init nodes = Map::new(
            |nid| NodeHelper::valid_nid(nid),
            |nid| NodeState::Empty,
        );
        init cursors = Map::new(
            |cpu| valid_cpu(cpu_num, cpu),
            |cpu| CursorState::Empty,
        );
    }
}

transition!{
    cursor_create_start(cpu: CpuId, nid: NodeId) {
        require(valid_cpu(pre.cpu_num, cpu));
        require(NodeHelper::valid_nid(nid));

        require(pre.cursors[cpu].is_Empty());
        let new_cursor = CursorState::Creating(nid, nid + NodeHelper::sub_tree_size(nid), nid);
        update cursors = pre.cursors.insert(cpu, new_cursor);
    }
}

transition!{
    node_acquire(cpu: CpuId, nid: NodeId) {
        require(valid_cpu(pre.cpu_num, cpu));
        require(NodeHelper::valid_nid(nid));

        require(pre.nodes[nid].is_Free());
        update nodes = pre.nodes.insert(nid, NodeState::Locked);

        require(pre.cursors[cpu].is_Creating());
        let st = pre.cursors[cpu].get_Creating_0();
        let en = pre.cursors[cpu].get_Creating_1();
        let cur_nid = pre.cursors[cpu].get_Creating_2();
        require(cur_nid <= nid < en);
        require(pre.is_empty_range(cur_nid, nid));
        update cursors = pre.cursors.insert(cpu, CursorState::Creating(st, en, nid + 1));
    }
}

transition!{
    cursor_create_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        require(pre.cursors[cpu].is_Creating());
        let st = pre.cursors[cpu].get_Creating_0();
        let en = pre.cursors[cpu].get_Creating_1();
        let cur_nid = pre.cursors[cpu].get_Creating_2();
        require(pre.is_empty_range(cur_nid, en));
        update cursors = pre.cursors.insert(cpu, CursorState::Hold(st, en));
    }
}

transition!{
    cursor_destroy_start(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        require(pre.cursors[cpu].is_Hold());
        let st = pre.cursors[cpu].get_Hold_0();
        let en = pre.cursors[cpu].get_Hold_1();
        update cursors = pre.cursors.insert(cpu, CursorState::Destroying(st, en, en));
    }
}

transition!{
    node_release(cpu: CpuId, nid: NodeId) {
        require(valid_cpu(pre.cpu_num, cpu));
        require(NodeHelper::valid_nid(nid));

        require(pre.nodes[nid].is_Locked());
        update nodes = pre.nodes.insert(nid, NodeState::Free);

        require(pre.cursors[cpu].is_Destroying());
        let st = pre.cursors[cpu].get_Destroying_0();
        let en = pre.cursors[cpu].get_Destroying_1();
        let cur_nid = pre.cursors[cpu].get_Destroying_2();
        require(st <= nid < cur_nid);
        require(pre.is_empty_range(nid + 1, cur_nid));
        update cursors = pre.cursors.insert(cpu, CursorState::Destroying(st, en, nid));
    }
}

transition!{
    cursor_destroy_end(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        require(pre.cursors[cpu].is_Destroying());
        let st = pre.cursors[cpu].get_Destroying_0();
        let en = pre.cursors[cpu].get_Destroying_1();
        let cur_nid = pre.cursors[cpu].get_Destroying_2();
        require(pre.is_empty_range(st, cur_nid));
        update cursors = pre.cursors.insert(cpu, CursorState::Empty);
    }
}

#[inductive(initialize)]
fn initialize_inductive(post: Self, cpu_num: CpuId) {}

#[inductive(cursor_create_start)]
fn cursor_create_start_inductive(pre: Self, post: Self, cpu: CpuId, nid: NodeId) { admit() }

#[inductive(node_acquire)]
fn node_acquire_inductive(pre: Self, post: Self, cpu: CpuId, nid: NodeId) { admit() }

#[inductive(cursor_create_end)]
fn cursor_create_end_inductive(pre: Self, post: Self, cpu: CpuId) { admit() }

#[inductive(cursor_destroy_start)]
fn cursor_destroy_start_inductive(pre: Self, post: Self, cpu: CpuId) { admit() }

#[inductive(node_release)]
fn node_release_inductive(pre: Self, post: Self, cpu: CpuId, nid: NodeId) { admit() }

#[inductive(cursor_destroy_end)]
fn cursor_destroy_end_inductive(pre: Self, post: Self, cpu: CpuId) {}

}

}

}