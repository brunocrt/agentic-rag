# Sample Architecture Notes

We currently run a core banking platform and integrate with multiple vendors.

## Identity
- Okta is used for authentication and authorization for internal apps.
- We are considering a customer IAM platform to unify SSO across products.

## Payments
- Apple Pay and Google Pay are desired for US-based customers.
- PayPal is being evaluated as an additional option.

## Risks
- Vendor lock-in is a concern for IAM decisions.
- Regulatory compliance and PCI scope must be managed carefully.

## Decisions
- Decision: Start with an API gateway in front of the channels.
- Decision: Use a cell-based architecture for critical payments workloads.
