"""Measure solo projection kernels while both arms use the qualified grouped uploads."""
import baseline_projections as parent

class SegmentedProjections(parent.ProjectionAdmission):
    def __init__(self,native,tuned):
        super().__init__(native,tuned)
        self.segmented_uploads=True

def run(*args,**kwargs):
    original=parent.ProjectionAdmission
    try:
        parent.ProjectionAdmission=SegmentedProjections
        return parent.run(*args,**kwargs)
    finally:
        parent.ProjectionAdmission=original
