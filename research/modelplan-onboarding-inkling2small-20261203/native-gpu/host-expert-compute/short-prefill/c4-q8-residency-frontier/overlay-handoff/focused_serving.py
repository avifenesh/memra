"""Use the measured placement workload with the direct host-mapping-only native child."""

import placement_serving as placement
from placement_serving import (
    client_for as client_for,
    quality_gate as quality_gate,
    view as view,
    workload as workload,
)


def joint_policy(here, common, build):
    parent = placement.read(here / "joint-parent.json")["build"]
    assert build["parent_commit"] == parent["native_commit"]
    assert build["digests"]["native.patch"] == placement.sha(here / "native.patch")
    assert build["binary_sha256"] == placement.sha(here / "visit-retention.native")
    return placement.joint_policy(here, common, parent)


def run(*args, **kwargs):
    return placement.run(*args, **kwargs, policy_for=joint_policy)
