"""Science routes: amplituhedron membership, polygon forms, MHV amplitudes and reference benchmarks."""

from typing import TYPE_CHECKING, Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.physics.benchmarks import list_benchmarks, run_benchmark
from amplituhedron.physics.kinematics import random_kinematics
from amplituhedron.physics.parke_taylor import mhv_amplitude
from amplituhedron.sdk.lab import Lab
from amplituhedron.server.schemas import ok_body, parse_number
from amplituhedron.tree.external_data import is_positive_data

if TYPE_CHECKING:
    from fastapi import APIRouter

__all__ = ["make_router"]


def make_router() -> "APIRouter":
    """The router of the science routes."""
    from fastapi import APIRouter, Query

    from amplituhedron.server.schemas import AmplitudeIn, ApiResult, FormIn, MembershipIn

    router = APIRouter()

    @router.post("/v1/tree/membership", response_model=ApiResult, tags=["amplituhedron"])
    def membership(request: MembershipIn) -> dict[str, Any]:
        lab = Lab(AmplituhedronParams(request.n, request.k, request.m))
        Z = None if request.Z is None else request.Z.exact()
        summary = lab.membership(request.Y.exact(), Z)
        result = {
            "inside": summary.inside,
            "k": summary.k,
            "m": summary.m,
            "var": summary.var,
            "flip_count": summary.flip_count,
            "required_flips": summary.required_flips,
        }
        return ok_body(
            result, status=summary.provenance.status.value, references=summary.provenance.references
        )

    @router.post("/v1/forms/polygon", response_model=ApiResult, tags=["forms"])
    def polygon(request: FormIn) -> dict[str, Any]:
        vertices = [[parse_number(v) for v in point] for point in request.points]
        Z = [[1, x, y] for x, y in vertices]
        if not is_positive_data(Z):
            raise ValidationError("the vertices must be in convex position, listed counter-clockwise")
        x, y = (parse_number(v) for v in request.at)
        Y = [1, x, y]
        lab = Lab(AmplituhedronParams(len(Z), 1, 2))
        value = lab.canonical_function(Y, Z)
        inside = lab.membership([Y], Z).inside
        result = {"form": value.form, "value": value.value, "inside": inside}
        return ok_body(result, status=value.provenance.status.value, references=value.provenance.references)

    @router.post("/v1/amplitudes/mhv", response_model=ApiResult, tags=["amplitudes"])
    def mhv(request: AmplitudeIn) -> dict[str, Any]:
        kinematics = random_kinematics(request.n, seed=request.seed)
        value = mhv_amplitude(kinematics, request.i, request.j)
        result = {"n": request.n, "seed": request.seed, "i": request.i, "j": request.j, "value": value}
        return ok_body(result, status="exact")

    @router.get("/v1/benchmarks", response_model=ApiResult, tags=["benchmarks"])
    def benchmarks(
        key: str | None = Query(default=None, description="Recompute the benchmark with this key."),
    ) -> dict[str, Any]:
        if key is None:
            rows = [
                {
                    "key": b.key,
                    "title": b.title,
                    "status": b.status.value,
                    "references": list(b.reference_keys),
                }
                for b in list_benchmarks()
            ]
            return ok_body(rows)
        outcome = run_benchmark(key)
        return ok_body(outcome.value, status=outcome.status.value, references=outcome.provenance.references)

    return router
