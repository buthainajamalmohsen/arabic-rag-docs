Enterprise Network Hardening Standard (Sample Document)

All Cisco Catalyst access and distribution switches must enforce dedicated unused native VLAN 999 on every 802.1Q trunk link. VLAN 1 must be pruned from allowed VLAN lists wherever it is not strictly required.

---page---

Remote Administration & ACL Hygiene

Cleartext Telnet (TCP/23) and unencrypted HTTP (TCP/80) management access are prohibited on all branch routers and switches. SSH (TCP/22) and HTTPS (TCP/443) must be restricted by Extended ACLs to the designated management subnet only.

---page---

Incident Visibility & Monitoring

Explicit deny ip any any entries at the end of production ACLs should include rate-limited logging for security monitoring in Splunk. All VPN endpoints must pass Cisco ISE posture compliance checks before accessing internal banking services.
