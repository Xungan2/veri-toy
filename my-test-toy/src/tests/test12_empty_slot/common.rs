use builtin::*;
use builtin_macros::*;

verus!{

#[is_variant]
pub enum SlotState {
    Empty,
    Free,
    Locked,
}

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

pub open spec fn valid_slot(size: nat, p: nat) -> bool {
    0 <= p < size
}

pub open spec fn valid_range(size: nat, l: nat, r: nat) -> bool {
    0 <= l < r <= size
}

}