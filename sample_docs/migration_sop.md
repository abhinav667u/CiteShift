# Legacy-to-Cloud Migration Standard Operating Procedure (SOP)

## Scope and Contacts
This SOP governs cutover from Legacy Auth API v1 to the containerized OAuth2 v2 platform.

Escalation lead: `ops-lead@legacycorp.example` | War-room hotline: `+1-415-555-0142`

Sample legacy webhook config to rotate prior to cutover:
```text
webhook_secret=mg_demo_a1b2c3d4e5f67890
```

## Dual-Write Shadow Mode
1. Mirror production authentication requests to v2 in non-blocking shadow mode.
2. Run dual-write shadow mode for 14 consecutive days before production cutover.
3. Compare HTTP status codes, role claims, and error envelopes between v1 and v2 nightly.

## Pre-Cutover Validation Gates
- Replayed shadow traffic must achieve at least 99.9% response parity.
- p95 authentication latency must remain under 180 ms under peak load.
- Production v2 tokens must rotate from HS256 to RS256 with automated JWKS key rotation every 30 days.

## Rollback Criteria and Recovery
Trigger an automatic rollback immediately if HTTP 5xx errors exceed 2% over a 5-minute rolling window or if token signature verification failures exceed 0.5%.

When rollback fires, revert 100% of traffic to legacy v1 within 10 minutes using the API gateway canary weight flag and notify the escalation lead.
