# Frozen Scoring Rules

This file fixes the evaluation rules before any `test` run.

## Acc

A sample is counted as `Acc=1` only if all conditions hold:

- JSON is schema-valid.
- All required test categories are present.
- No fatal hallucination is detected.
- All generated test cases keep the correct method and path.
- All generated expected status codes are supported by the spec.

## Score

Total score is out of 100:

- Structure correctness: 20
- Test coverage: 35
- Spec consistency: 25
- Assertion quality: 10
- Non-hallucination: 10

## Required Test Categories

The converter derives required categories from the spec:

- `happy_path`: always required.
- `required_param_missing`: required if any parameter or request body is required.
- `boundary_value`: required if parameter or body schema carries boundary-like constraints.
- `invalid_value`: required for body-carrying write operations.
- `auth`: required when security schemes are present.
- `pagination`: required when pagination cues appear in query params or description.
- `resource_not_found`: required when the path includes path parameters.

## Fatal Hallucination Rules

The scorer currently treats the following as fatal:

- Method mismatch with the target operation.
- Path mismatch with the target operation.
- Expected status code not present in the documented responses and not covered by `default` or `xXX`.
- Unsupported query parameter names.
- Unsupported path parameter names.
- Unsupported header names other than common transport headers.

This file is intentionally conservative and should be updated only on `dev`, then frozen before `test`.
