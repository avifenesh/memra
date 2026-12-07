# Four-user recovery for the 339-donor expert placement

Sponsored job `323fea8e` completed two reference bursts. Loading its expanded placement required 146,573,950,976 additional bytes of host pages. The guest reported 145,806,839,808 bytes available, a deficit of 767,111,168 bytes. The candidate ended during handoff. [Native memory receipt](host-deferred.json) · [Failure and recovery accounting](recovery.json)

The recovered trial uses the same native placement and the already authenticated 339-expert disk overlay. Its host and device tmpfs page counts match the reference. At the failed handoff's memory availability the new layout would leave 3,518,021,632 bytes. Sponsor preflight verified 6,275 fixed experts, a maximum of 765 reusable slots, 782 file-backed experts, and identical base GPU allocation. The old job used six projection rules. Recovery uses the eight-rule joint Q8 and shortlist reference shared with the 680-donor trial. [Verified composition and client controls](preflight.json)

Job `67f97fa1` will run two four-user bursts per load in reference, candidate, reference order. The seven-minute wake collects the native quality checks, original SSE timestamps and worker CPU measurements. Candidate throughput and TTFT are pending. [Sponsor submission](job.json)
