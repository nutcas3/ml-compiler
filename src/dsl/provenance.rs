use crate::ir::Provenance;
use std::panic::Location;

#[track_caller]
pub(crate) fn provenance() -> Provenance {
    let location = Location::caller();
    Provenance {
        file: location.file(),
        line: location.line(),
        column: location.column(),
    }
}
