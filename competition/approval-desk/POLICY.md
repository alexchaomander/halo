# Who approved the purchase?

Columbia asks its cardholders to keep their own approval out of their transactions. Give our purchasing desk two records. In one, a colleague signed off. In the other, the buyer signed off. If the register says both approvals are active, the gate sees the same file twice.

That example illustrates where an institution must do work before a language model sees a request. Someone or something has to establish who the buyer was, who signed and whether that combination was allowed. A second language model reading the same incomplete register would have no additional evidence.

## What we checked

On December 13, 2026, we searched public university sites for receiving and invoice matching, delegated authority, card restrictions and order changes. We selected six pages per theme, then added a Treasurer FAQ about expiration after seeing how rarely the first pages addressed it explicitly. Firecrawl Local 0.1.1 fetched 25 URLs with cloud handoff and browser rendering disabled. Two extractions were empty and one site denied access. We excluded those three. We reviewed the resulting Markdown and manually selected one purchasing distinction from each of 22 documents. Some are procedures or FAQs. Two pages come from Indiana University.

The [source index](policy.json) contains the URLs, collection details, hashes of the local Markdown output, short paraphrases, codes, exclusions and probe outcomes. It contains no source pages. A new capture can differ as websites change. With the official [Firecrawl Local implementation](https://github.com/firecrawl/firecrawl/tree/main/apps/local), the collection command for a selected public URL was

    FIRECRAWL_CLOUD=off firecrawl-local scrape "$URL" --browser never --markdown

**Direct** means a selected distinction has an analogue in the existing gate once the register is populated. Four did. **Upstream** means that enforcing the selected rule requires an additional fact, calculation or workflow step. Eighteen did. The labels apply to our chosen examples. The sample was purposive, the coding was interpretive and the topics differ in scope. These counts cannot estimate policy coverage across institutions. We have no independent labels or real transactions from these institutions.

## Why the differences matter

[Drexel](https://drexel.edu/procurement/purchasing-and-payments/sap-ariba/changes) describes a versioned requisition moving through approvals. [UCLA](https://purchasing.ucla.edu/campus-purchasing/purchase-order/modifications) explains how a change without a price increase can bypass some central review. A revision alone cannot tell a desk which people must approve it. [Indiana](https://treasurer.indiana.edu/resources/signature-authority/faq.html) also describes authority ending when responsibilities change. The gate can check a recorded expiry or revocation. It cannot infer a job change.

Our examples draw analogies between different workflows. The frozen task routes exceptions to review. It grants no payment or signature authority. This exercise cannot establish compliance or model transfer.

## Reproduce the seven contrasts

Run within this directory using Python 3.

    python -B check_policy.py

The script sends invented records directly to the unchanged gate in approval_eval.py. It starts with a single supported check and an active approval at the last valid turn. Removing support, contradicting it, changing the authorized revision or moving expiry back a turn each changes the ruling. Three further changes affect only the hypothetical business context. They describe [self-approval](https://universitypolicies.columbia.edu/content/purchasing-card-policy), [split purchases](https://www.cu.edu/psc/procurement-card-handbook/violations-and-prohibited-transactions) and [financial limits](https://policy.umn.edu/operations/contracts). Our projection deliberately leaves those facts outside the current fields. The script verifies byte-identical gate inputs in each of these three contrasts. They illustrate an information boundary by construction. They are neither independent model errors nor seven new held cases.

Before adding authority, we would test the upstream process that sets an approval to active. An identity match could disqualify a signer, related purchases could exceed a limit together and a new role could invalidate an otherwise current grant. Each test needs an independently adjudicated decision and a record of the check. None of these sources or probes entered training, model evaluation or checkpoint selection.
