"""Seeded synthetic corpus: 60 docs, 10 topics x 6 docs (1 overview + 5 specific).

Fictional "Northwind Analytics" SaaS support knowledge base. Every doc is
generated from the templates below with a fixed seed, so the corpus is
identical on every run. Doc ids are stable: "<topic>-overview" and
"<topic>-<key>".
"""

import json
import random

SEED = 42

# Each topic: an overview doc that lists every specific's key numbers, plus
# five specific docs that go deep on one item. The overview is the right
# answer for general questions; the specific doc is the right answer for
# questions about that one item. That is what makes the eval fair: the
# retrievers have to pick the right granularity, not just the right topic.
TOPICS = {
    "pricing": {
        "label": "Pricing",
        "overview": {
            "title": "Northwind Analytics pricing plans overview",
            "sentences": [
                "Northwind Analytics has four paid plans: Starter at $29 per month, Growth at $79 per month, Pro at $199 per month, and Enterprise at $499 per month.",
                "Every plan includes unlimited dashboards, email support, and access to the reporting API.",
                "The Starter plan is the cheapest plan and is aimed at small teams getting started with analytics.",
                "The Enterprise plan is the most expensive plan and adds a dedicated success manager and a 99.9% uptime SLA.",
                "Annual billing gives you two months free on every plan, so Growth costs $790 per year instead of $948.",
                "You can switch plans at any time and the change is prorated to your next invoice.",
            ],
        },
        "specifics": [
            {
                "key": "starter",
                "title": "Starter plan pricing",
                "sentences": [
                    "The Starter plan costs $29 per month when billed monthly.",
                    "Starter includes 3 seats, 10,000 events per month, and unlimited dashboards.",
                    "Starter is the cheapest plan we offer and the best fit for a small team just getting started.",
                ],
            },
            {
                "key": "growth",
                "title": "Growth plan pricing",
                "sentences": [
                    "The Growth plan costs $79 per month when billed monthly.",
                    "Growth includes 10 seats, 100,000 events per month, and all Starter features plus funnels and cohorts.",
                    "Growth is our most popular plan for teams that have outgrown Starter.",
                ],
            },
            {
                "key": "pro",
                "title": "Pro plan pricing",
                "sentences": [
                    "The Pro plan costs $199 per month when billed monthly.",
                    "Pro includes 25 seats, 1,000,000 events per month, and all Growth features plus SSO and audit logs.",
                    "Pro is aimed at larger teams that need security controls and higher event volume.",
                ],
            },
            {
                "key": "enterprise",
                "title": "Enterprise plan pricing",
                "sentences": [
                    "The Enterprise plan costs $499 per month when billed monthly.",
                    "Enterprise includes unlimited seats, unlimited events, and all Pro features plus a dedicated success manager and a 99.9% uptime SLA.",
                    "Enterprise is the most expensive plan and is priced for organisations with custom security and support needs.",
                ],
            },
            {
                "key": "annual",
                "title": "Annual billing discount",
                "sentences": [
                    "Paying annually gives you two months free on every plan.",
                    "Growth on annual billing costs $790 per year instead of $948, and Starter costs $290 per year instead of $348.",
                    "Annual billing is charged once a year on your signup anniversary and you can cancel at renewal.",
                ],
            },
        ],
    },
    "api_limits": {
        "label": "API rate limits",
        "overview": {
            "title": "API rate limits overview",
            "sentences": [
                "API rate limits depend on your plan: Free allows 100 requests per day, Starter allows 1,000 requests per day, Growth allows 10,000 requests per day, and Pro allows 100,000 requests per day.",
                "Enterprise plans have unlimited API requests.",
                "Limits reset at midnight UTC and are counted per API key.",
                "When you exceed a limit the API returns HTTP 429 and a Retry-After header telling you how many seconds to wait.",
                "The highest limit is the Pro plan at 100,000 requests per day, and the lowest limit is the Free plan at 100 requests per day.",
                "You can check your current usage in Settings, then API usage, where the dashboard shows requests used and requests remaining.",
            ],
        },
        "specifics": [
            {
                "key": "free",
                "title": "Free plan API limit",
                "sentences": [
                    "The Free plan allows 100 API requests per day.",
                    "The Free plan has the lowest API limit of any plan and is meant for trying out the API.",
                    "Free plan limits reset at midnight UTC.",
                ],
            },
            {
                "key": "starter",
                "title": "Starter plan API limit",
                "sentences": [
                    "The Starter plan allows 1,000 API requests per day.",
                    "Starter API keys are counted separately per key and reset at midnight UTC.",
                    "If you need more than 1,000 requests per day, upgrade to Growth.",
                ],
            },
            {
                "key": "growth",
                "title": "Growth plan API limit",
                "sentences": [
                    "The Growth plan allows 10,000 API requests per day.",
                    "Growth API usage is shown in the dashboard under Settings, then API usage.",
                    "Growth is the most popular plan for teams calling the API from production code.",
                ],
            },
            {
                "key": "pro",
                "title": "Pro plan API limit",
                "sentences": [
                    "The Pro plan allows 100,000 API requests per day.",
                    "Pro has the highest API limit of the standard plans, and Enterprise is unlimited.",
                    "Pro plan customers can request a limit increase from support if 100,000 requests per day is not enough.",
                ],
            },
            {
                "key": "burst",
                "title": "API burst limits and 429 responses",
                "sentences": [
                    "In addition to the daily limit there is a burst limit of 10 requests per second.",
                    "When you exceed either limit the API returns HTTP 429 with a Retry-After header in seconds.",
                    "Wait for the number of seconds in Retry-After before retrying, and use exponential backoff for repeated 429 responses.",
                ],
            },
        ],
    },
    "billing": {
        "label": "Billing",
        "overview": {
            "title": "Billing overview",
            "sentences": [
                "Invoices are issued on the first day of each billing month and charged to your card on file.",
                "You can pay by card or, on Pro and Enterprise, by invoice with net-30 terms.",
                "Failed payments are retried automatically after 3 days and again after 7 days before the account is paused.",
                "Plan changes are prorated: upgrading mid-month charges only the difference for the remaining days.",
                "Taxes such as VAT are added to your invoice based on your billing country.",
                "Your billing history and all past invoices are available under Settings, then Billing.",
            ],
        },
        "specifics": [
            {
                "key": "invoices",
                "title": "When invoices are issued",
                "sentences": [
                    "Invoices are issued on the first day of each billing month.",
                    "Each invoice lists the plan charge, any extra seats, and any overage fees for the period.",
                    "You can download any invoice as a PDF from Settings, then Billing, then Invoice history.",
                ],
            },
            {
                "key": "payment_methods",
                "title": "Payment methods",
                "sentences": [
                    "You can pay by Visa, Mastercard, or American Express.",
                    "Pro and Enterprise customers can also pay by invoice with net-30 payment terms.",
                    "Update your card from Settings, then Billing, then Payment method, and the change applies to the next invoice.",
                ],
            },
            {
                "key": "failed_payments",
                "title": "Failed payments and retries",
                "sentences": [
                    "If a payment fails, we retry the charge automatically after 3 days and again after 7 days.",
                    "You get an email after each failed attempt telling you to update your payment method.",
                    "If both retries fail, the account is paused until a valid payment method is added.",
                ],
            },
            {
                "key": "proration",
                "title": "Proration when changing plans",
                "sentences": [
                    "Upgrading mid-month charges only the price difference for the remaining days of the month, so the prorated charge covers just those days.",
                    "Downgrading mid-month applies a credit for the unused days to your next invoice.",
                    "Proration is calculated daily, so a prorated charge never bills you twice for the same day.",
                ],
            },
            {
                "key": "taxes",
                "title": "Taxes and VAT",
                "sentences": [
                    "VAT and other taxes are added to your invoice based on the billing country on your account.",
                    "Enter a valid VAT number in Settings, then Billing, and VAT is removed from future invoices.",
                    "Tax-exempt organisations can upload a certificate and we will stop charging tax.",
                ],
            },
        ],
    },
    "security_sso": {
        "label": "Security and SSO",
        "overview": {
            "title": "Security and single sign-on overview",
            "sentences": [
                "Northwind Analytics supports SAML single sign-on on the Pro and Enterprise plans.",
                "Two-factor authentication is available on every plan and can be enforced for a whole workspace on Pro and Enterprise.",
                "Audit logs record every login, plan change, and data export, and are kept for 90 days on Pro and 365 days on Enterprise.",
                "All data is encrypted at rest with AES-256 and in transit with TLS 1.2 or higher.",
                "SCIM user provisioning is available on Enterprise to sync users and groups from your identity provider.",
                "Role-based access control lets admins define editor and viewer roles for each workspace.",
            ],
        },
        "specifics": [
            {
                "key": "saml",
                "title": "Setting up SAML single sign-on",
                "sentences": [
                    "SAML single sign-on is available on the Pro and Enterprise plans.",
                    "To set it up, go to Settings, then Security, then Single sign-on, and paste your identity provider metadata URL.",
                    "We support Okta, Azure AD, Google Workspace, and any SAML 2.0 identity provider.",
                ],
            },
            {
                "key": "scim",
                "title": "SCIM user provisioning",
                "sentences": [
                    "SCIM provisioning is available on the Enterprise plan only.",
                    "SCIM syncs users and groups automatically from your identity provider, so leavers lose access immediately.",
                    "Enable SCIM from Settings, then Security, then User provisioning, using the SCIM base URL and token shown there.",
                ],
            },
            {
                "key": "two_factor",
                "title": "Two-factor authentication",
                "sentences": [
                    "Two-factor authentication is available on every plan, using an authenticator app or SMS.",
                    "Workspace admins on Pro and Enterprise can require two-factor authentication for every member.",
                    "If you lose your second factor, an admin can reset it from the member settings page.",
                ],
            },
            {
                "key": "audit_logs",
                "title": "Audit logs",
                "sentences": [
                    "Audit logs record logins, plan changes, exports, and permission changes.",
                    "Logs are kept for 90 days on the Pro plan and 365 days on the Enterprise plan.",
                    "Export audit logs as CSV from Settings, then Security, then Audit log.",
                ],
            },
            {
                "key": "encryption",
                "title": "Encryption at rest and in transit",
                "sentences": [
                    "All customer data is encrypted at rest with AES-256.",
                    "All traffic is encrypted in transit with TLS 1.2 or higher, and older TLS versions are rejected.",
                    "Encryption keys are managed by our cloud provider and rotated automatically every year.",
                ],
            },
        ],
    },
    "exports": {
        "label": "Data exports",
        "overview": {
            "title": "Exporting your data overview",
            "sentences": [
                "You can export data as CSV from any report, as a scheduled email report, or in bulk through the export API.",
                "CSV exports include up to 100,000 rows per file and are available on every plan.",
                "Scheduled reports can be emailed daily, weekly, or monthly to any address on your workspace.",
                "Bulk export through the API is available on Growth and above and returns JSON or Parquet.",
                "Exported data is retained in your download history for 90 days.",
                "GDPR deletion requests remove your exported files as well as the underlying account data within 30 days.",
            ],
        },
        "specifics": [
            {
                "key": "csv",
                "title": "CSV exports",
                "sentences": [
                    "Export any report as CSV from the report menu, then Export, then CSV.",
                    "Each CSV file includes up to 100,000 rows; larger reports are split into multiple files.",
                    "CSV exports are available on every plan, including Free.",
                ],
            },
            {
                "key": "scheduled",
                "title": "Scheduled email reports",
                "sentences": [
                    "Scheduled reports are emailed daily, weekly, or monthly to any address on your workspace.",
                    "Set one up from a report, then Schedule, then pick the frequency and recipients.",
                    "Scheduled reports are available on the Growth plan and above.",
                ],
            },
            {
                "key": "api_bulk",
                "title": "Bulk export through the API",
                "sentences": [
                    "Bulk export through the API is available on Growth and above and returns JSON or Parquet.",
                    "Bulk exports run asynchronously: start one with POST /v1/exports and poll the status endpoint until it is ready.",
                    "A bulk export can include up to 10 million rows and the download link expires after 7 days.",
                ],
            },
            {
                "key": "retention",
                "title": "Export retention",
                "sentences": [
                    "Exported files stay in your download history for 90 days.",
                    "After 90 days the download link expires, but you can re-export the same report at any time.",
                    "Admins can delete a single export early from Settings, then Data, then Export history.",
                ],
            },
            {
                "key": "gdpr",
                "title": "GDPR deletion requests",
                "sentences": [
                    "A GDPR deletion request removes your account data and all exported files within 30 days.",
                    "Submit a request from Settings, then Privacy, then Request data deletion.",
                    "We confirm by email once deletion is complete, and the confirmation includes a reference number.",
                ],
            },
        ],
    },
}

TOPICS.update({
    "integrations": {
        "label": "Integrations",
        "overview": {
            "title": "Integrations overview",
            "sentences": [
                "Northwind Analytics integrates with Slack, Salesforce, Zapier, and HubSpot, and offers a custom API for anything else.",
                "The Slack integration posts a daily summary and alerts to a channel of your choice.",
                "The Salesforce integration syncs accounts and opportunities into Northwind nightly.",
                "Zapier connects Northwind to more than 6,000 apps with no code, using triggers and actions.",
                "The HubSpot integration syncs contacts and deals both ways every 15 minutes.",
                "Custom API integrations use the same REST API and API keys as the reporting API.",
            ],
        },
        "specifics": [
            {
                "key": "slack",
                "title": "Slack integration",
                "sentences": [
                    "The Slack integration posts a daily summary and alerts to a channel of your choice.",
                    "Connect it from Settings, then Integrations, then Slack, and pick the channel for each alert type.",
                    "Slack alerts fire when a metric moves more than 20% from its 7-day average.",
                ],
            },
            {
                "key": "salesforce",
                "title": "Salesforce integration",
                "sentences": [
                    "The Salesforce integration syncs accounts and opportunities into Northwind nightly.",
                    "Mapping is automatic for standard fields, and custom fields can be mapped in the integration settings.",
                    "Salesforce sync is available on the Growth plan and above.",
                ],
            },
            {
                "key": "zapier",
                "title": "Zapier integration",
                "sentences": [
                    "Zapier connects Northwind to more than 6,000 apps with no code.",
                    "Use a Northwind trigger, such as a new high-value event, to start a Zap, or a Northwind action to push data in.",
                    "Zapier is available on every plan and uses your normal API rate limit.",
                ],
            },
            {
                "key": "hubspot",
                "title": "HubSpot integration",
                "sentences": [
                    "The HubSpot integration syncs contacts and deals both ways every 15 minutes.",
                    "Duplicates are merged on email address, and the most recently updated record wins.",
                    "HubSpot sync is available on the Pro plan and above.",
                ],
            },
            {
                "key": "custom_api",
                "title": "Custom API integrations",
                "sentences": [
                    "Custom integrations use the same REST API as the reporting API, with an API key from Settings, then API keys.",
                    "The API supports JSON requests and responses, and every endpoint is documented at docs.northwind.example.",
                    "API keys can be scoped read-only, which is the recommended scope for a custom integration.",
                ],
            },
        ],
    },
    "refunds": {
        "label": "Refunds",
        "overview": {
            "title": "Refund policy overview",
            "sentences": [
                "We offer a 30-day money-back guarantee on every paid plan, no questions asked.",
                "Approved refunds are processed within 5 to 10 business days back to the original payment method.",
                "Partial refunds are available when you downgrade mid-cycle: we credit the unused days to your next invoice.",
                "Chargebacks should be avoided by contacting support first, because a chargeback freezes the account while the bank investigates.",
                "If you prefer, we can issue account credit instead of a refund, and credit never expires.",
                "Refund requests are handled by emailing support@northwind.example with your invoice number.",
            ],
        },
        "specifics": [
            {
                "key": "policy_30day",
                "title": "30-day money-back guarantee",
                "sentences": [
                    "Every paid plan comes with a 30-day money-back guarantee, no questions asked.",
                    "The 30 days start on your first payment date, not on the day you sign up.",
                    "To claim it, email support@northwind.example with your invoice number before day 30.",
                ],
            },
            {
                "key": "processing_time",
                "title": "How long refunds take",
                "sentences": [
                    "Approved refunds are processed within 5 to 10 business days.",
                    "The money returns to the original payment method, usually your card, and your bank may take 2 extra days to show it.",
                    "You get an email as soon as the refund is sent, with the refund amount and reference number.",
                ],
            },
            {
                "key": "partial",
                "title": "Partial refunds",
                "sentences": [
                    "Partial refunds are available when you downgrade mid-cycle.",
                    "We credit the unused days of the higher plan to your next invoice instead of refunding cash.",
                    "If you cancel entirely, the remaining balance is refunded to your original payment method.",
                ],
            },
            {
                "key": "chargebacks",
                "title": "Chargebacks",
                "sentences": [
                    "Please contact support before filing a chargeback, because a chargeback freezes the account while the bank investigates.",
                    "A chargeback takes 30 to 60 days to resolve and during that time the workspace is read-only.",
                    "If the bank rules in your favour, the refunded amount is returned to your card automatically.",
                ],
            },
            {
                "key": "credits",
                "title": "Account credit instead of a refund",
                "sentences": [
                    "We can issue account credit instead of a cash refund, and credit never expires.",
                    "Credit is applied automatically to your next invoice before any card is charged.",
                    "You can check your credit balance under Settings, then Billing, then Credit balance.",
                ],
            },
        ],
    },
    "onboarding": {
        "label": "Onboarding",
        "overview": {
            "title": "Getting started overview",
            "sentences": [
                "Getting started takes about 15 minutes: create a workspace, import your data, invite your team, and pick a template.",
                "You can import data from a CSV file or migrate from Google Analytics, Mixpanel, or Amplitude.",
                "Invite teammates from Settings, then Members, and they get an email to join the workspace.",
                "Report templates cover the most common setups, including SaaS metrics, e-commerce, and product analytics.",
                "A migration from a competitor usually takes under an hour, and our team can help with large imports.",
                "The onboarding checklist in the app tracks your progress and marks each step done as you finish it.",
            ],
        },
        "specifics": [
            {
                "key": "import_csv",
                "title": "Importing data from CSV",
                "sentences": [
                    "Import data from a CSV file up to 500 MB from Settings, then Data, then Import.",
                    "Map each column to a Northwind field, preview the first 10 rows, and then start the import.",
                    "Imports usually finish within 10 minutes and you get an email when the data is ready.",
                ],
            },
            {
                "key": "invite_team",
                "title": "Inviting your team",
                "sentences": [
                    "Invite teammates from Settings, then Members, by entering their email addresses.",
                    "Each invitee gets an email with a link to join the workspace and pick their own password.",
                    "Invites expire after 7 days, and you can resend an expired invite from the same page.",
                ],
            },
            {
                "key": "templates",
                "title": "Report templates",
                "sentences": [
                    "Report templates cover SaaS metrics, e-commerce, and product analytics.",
                    "Pick a template when you create a report, and it comes pre-built with the usual charts and filters.",
                    "Templates can be edited like any other report, so use one as a starting point and change it freely.",
                ],
            },
            {
                "key": "migration",
                "title": "Migrating from another tool",
                "sentences": [
                    "You can migrate from Google Analytics, Mixpanel, or Amplitude using the built-in migration tool.",
                    "A migration usually takes under an hour, and historical data is imported for up to 12 months back.",
                    "For large imports over 10 million events, contact support and our team will run the migration for you.",
                ],
            },
            {
                "key": "checklist",
                "title": "Onboarding checklist",
                "sentences": [
                    "The onboarding checklist in the app tracks your progress through setup.",
                    "It marks each step done as you finish it: create a workspace, import data, invite your team, and build your first report.",
                    "You can hide the checklist at any time from the help menu, and it will not come back.",
                ],
            },
        ],
    },
    "webhooks": {
        "label": "Webhooks",
        "overview": {
            "title": "Webhooks overview",
            "sentences": [
                "Webhooks send a POST request to your endpoint when an event happens, such as a new subscription or a failed payment.",
                "Available events include subscription.created, subscription.cancelled, payment.failed, and report.ready.",
                "Deliveries are retried 3 times with exponential backoff if your endpoint returns an error.",
                "Every webhook request is signed with HMAC-SHA256 using a signing secret, so you can verify it really came from us.",
                "You can have up to 10 webhook endpoints per workspace on Growth and above.",
                "Each delivery includes an event id, a timestamp, and a JSON payload describing the event.",
            ],
        },
        "specifics": [
            {
                "key": "events",
                "title": "Webhook event types",
                "sentences": [
                    "Available webhook events include subscription.created, subscription.cancelled, payment.failed, and report.ready.",
                    "Subscribe to events when you create the endpoint, and you can change the selection later.",
                    "New event types are announced in the changelog before they are added.",
                ],
            },
            {
                "key": "retries",
                "title": "Webhook delivery retries",
                "sentences": [
                    "Failed webhook deliveries are retried 3 times with exponential backoff.",
                    "The first retry happens after 1 minute, the second after 5 minutes, and the third after 30 minutes.",
                    "If all 3 retries fail, the delivery is marked as failed and shown in the delivery log.",
                ],
            },
            {
                "key": "signatures",
                "title": "Verifying webhook signatures",
                "sentences": [
                    "Every webhook request is signed with HMAC-SHA256 using your endpoint signing secret.",
                    "The signature is in the X-Northwind-Signature header, computed over the raw request body.",
                    "Compare it with a signature you compute yourself, using a constant-time comparison, and reject the request if they differ.",
                ],
            },
            {
                "key": "endpoints",
                "title": "Setting up a webhook endpoint",
                "sentences": [
                    "Create an endpoint from Settings, then Webhooks, then Add endpoint, and paste your HTTPS URL.",
                    "Your endpoint must return HTTP 200 within 5 seconds, or the delivery counts as failed.",
                    "You can have up to 10 webhook endpoints per workspace on Growth and above.",
                ],
            },
            {
                "key": "payloads",
                "title": "Webhook payload format",
                "sentences": [
                    "Each webhook delivery is a JSON payload with an event id, a timestamp, and an event object.",
                    "The event object for subscription.created includes the customer id, the plan, and the amount in cents.",
                    "Payloads are always sent with Content-Type application/json.",
                ],
            },
        ],
    },
    "teams_seats": {
        "label": "Teams and seats",
        "overview": {
            "title": "Teams and seats overview",
            "sentences": [
                "A seat is one person with access to your workspace, and each plan includes a number of seats: Starter includes 3 seats, Growth includes 10 seats, and Pro includes 25 seats.",
                "Extra seats cost $15 per seat per month on any plan, and are added to your next invoice.",
                "Roles are admin, editor, and viewer: admins manage billing and members, editors build reports, and viewers only read them.",
                "Guest users are free and can view a single shared report without taking a seat.",
                "Enterprise plans include unlimited seats.",
                "Removing a seat takes effect immediately, and the unused days are credited to your next invoice.",
            ],
        },
        "specifics": [
            {
                "key": "add_seat",
                "title": "Adding extra seats",
                "sentences": [
                    "Extra seats cost $15 per seat per month on any plan.",
                    "Add a seat from Settings, then Members, then Add seat, and it is billed on your next invoice.",
                    "Seats added mid-month are prorated, so you pay only for the remaining days.",
                ],
            },
            {
                "key": "roles",
                "title": "Roles and permissions",
                "sentences": [
                    "There are three roles: admin, editor, and viewer.",
                    "Admins manage billing, members, and workspace settings, and can change other members roles.",
                    "Editors build and edit reports and dashboards, while viewers can only read them.",
                ],
            },
            {
                "key": "guests",
                "title": "Guest users",
                "sentences": [
                    "Guest users are free and can view a single shared report without taking a paid seat.",
                    "Invite a guest by sharing a report link with view-only access, and they do not need a Northwind account.",
                    "Guests cannot see other reports, edit anything, or invite other people.",
                ],
            },
            {
                "key": "seat_limits",
                "title": "Seat limits per plan",
                "sentences": [
                    "Starter includes 3 seats, Growth includes 10 seats, and Pro includes 25 seats.",
                    "Enterprise plans include unlimited seats.",
                    "If you reach your seat limit, add extra seats at $15 per seat per month or upgrade your plan.",
                ],
            },
            {
                "key": "remove_seat",
                "title": "Removing a seat",
                "sentences": [
                    "Removing a seat takes effect immediately and the person loses access at once.",
                    "The unused days of a removed seat are credited to your next invoice.",
                    "Remove a seat from Settings, then Members, then the member menu, then Remove.",
                ],
            },
        ],
    },
})


def build_corpus(seed=SEED):
    """Generate the 60-doc corpus. Deterministic for a fixed seed.

    Sentence order inside each doc is shuffled with the seeded RNG so docs
    read naturally and no retriever can exploit sentence position.
    """
    rng = random.Random(seed)
    docs = []
    for topic, spec in TOPICS.items():
        ov = spec["overview"]
        sents = list(ov["sentences"])
        rng.shuffle(sents)
        docs.append(
            {
                "id": f"{topic}-overview",
                "topic": topic,
                "title": ov["title"],
                "body": " ".join(sents),
            }
        )
        for s in spec["specifics"]:
            sents = list(s["sentences"])
            rng.shuffle(sents)
            docs.append(
                {
                    "id": f"{topic}-{s['key']}",
                    "topic": topic,
                    "title": s["title"],
                    "body": " ".join(sents),
                }
            )
    return docs


def save_corpus(path, seed=SEED):
    docs = build_corpus(seed)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, sort_keys=True)
    return docs


def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "data/corpus.json"
    docs = save_corpus(out)
    print(f"Wrote {len(docs)} docs to {out}")
