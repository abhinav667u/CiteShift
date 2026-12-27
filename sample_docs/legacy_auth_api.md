# Legacy Auth API v1 Specification

## Overview
Legacy Auth API v1 handles session authentication for internal portals. This service is scheduled for deprecation on 2027-06-30 and must migrate to OAuth2 v2 at `/v2/oauth/token`.

For migration questions contact `auth-team@legacycorp.example` or the on-call engineer at `+1-415-555-0199`.

## Endpoints
- `POST /v1/login`: Accepts username and password JSON payload and returns an HMAC-SHA256 session token valid for 24 hours.
- `POST /v1/refresh`: Issues a new session token when called with a non-expired token.
- `GET /v1/userinfo`: Returns user profile and role claims. Callers must pass both `Authorization: Bearer mg_demo_9f8e7d6c5b4a3210` and the `X-Legacy-Client` header.

## Rate Limits and Sample Credentials
All legacy authentication endpoints enforce a rate limit of 60 requests per minute per client IP. Excess traffic receives HTTP `429 Too Many Requests`.

Legacy sandbox configuration example:
```text
api_key=mg_demo_1122334455667788
```

## OAuth2 v2 Mapping
| Legacy v1 | Target v2 | Token TTL |
|---|---|---|
| `POST /v1/login` | `POST /v2/oauth/token` | 60 minutes |
| `POST /v1/refresh` | `POST /v2/oauth/token` (`refresh_token` grant) | 60 minutes |
| `GET /v1/userinfo` | `GET /v2/oidc/userinfo` | 60 minutes |
