# Privacy, Security, and Responsible Operation

> **Legal Notice:** Software controls alone do not guarantee legal compliance. Qualified legal counsel must review deployment policies, signage, retention schedules, and employee/customer notices prior to production use in any jurisdiction.

## Core Privacy & Ethical Safeguards

1. **No Biometric or Facial Recognition:** The platform never performs facial recognition, face-based identity matching, or persistent cross-visit customer profiling.
2. **No Demographic or Emotional Inference:** Suspiciousness or incident triggers never use race, gender, age, religion, emotion, or personality inference.
3. **Temporary Anonymous Tracking:** Tracks are camera-local and ephemeral (`Person #101`, `Person #102`), retained only for active window analysis and linked incident review.
4. **Non-Accusatory Incident Classification:** Automated detections emit candidate classifications (`possible_item_concealment`, `unattended_object_detected`, `possible_restricted_area_entry`) rather than legal conclusions of theft or criminal intent.
5. **Human-in-the-Loop Requirement:** No automated enforcement, punitive action, or external law-enforcement escalation occurs without explicit human review.
6. **Credential & Stream Protection:** RTSP URLs containing embedded passwords are encrypted/redacted before persistence or API serialization; credentials are never logged or exposed to the browser.
7. **Auditability & Retention:** Evidence access, exports, rule activations, and dismissals are logged in `audit_logs`. Configurable retention (`EVIDENCE_RETENTION_DAYS`) governs automated cleanup.
8. **Face Blurring Support:** Default dashboard thumbnails support face blurring when enabled in evidence processing (Phase 6+), restricting unblurred original clips to authorized reviewers.

## Indian Deployment & DPDP Framework Checklist

For deployments in India under the **Digital Personal Data Protection (DPDP) Act, 2023** and applicable surveillance regulations:

- [ ] **Lawful Purpose & Notice:** Display clear, accessible CCTV monitoring notices at all store/facility entrances explaining purpose, data fiduciary contact details, and retention duration.
- [ ] **Data Minimization:** Capture and retain only footage and snapshots necessary for legitimate security and safety purposes; avoid recording unrelated public areas.
- [ ] **Storage Limitation:** Enforce automatic deletion of routine footage and non-escalated clips per the configured retention schedule (`EVIDENCE_RETENTION_DAYS`).
- [ ] **Access Controls & RBAC:** Restrict live feeds, raw evidence exports, and incident dismissal to authenticated personnel with least-privilege roles.
- [ ] **Data Security Safeguards:** Enforce HTTPS/TLS in production, encrypt credentials at rest, isolate camera VLANs, and keep audit trails of all evidence views/exports.
- [ ] **Grievance & Correction Mechanism:** Support prompt incident dismissal, correction of false alerts, and deletion of erroneously retained records.
- [ ] **Qualified Legal Review:** Obtain formal sign-off from legal counsel regarding DPDP Act applicability, employee workplace privacy, and local police/municipal CCTV rules before going live.
