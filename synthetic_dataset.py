"""
Synthetic B2B email dataset for calibration research.

Generates 50 email pairs (100 emails total): one high-quality and one
low-quality email for each of 50 distinct B2B sales scenarios. This
paired design controls for topic effects — any calibration difference
between high and low emails within the same scenario is attributable to
quality perception, not subject matter.

Design principles:
    - High-quality emails follow evidence-based outreach practices from
      Lemlist, Woodpecker, and SalesLoft benchmarks: personalization,
      specific value props, social proof, and clear CTAs.
    - Low-quality emails exhibit common failure modes: generic openers,
      vague claims, feature dumps, and pushy language.
    - Scenarios span diverse B2B verticals and personas to test calibration
      across domains, not just on a single niche.
    - Ground truth labels are binary: 1 = high quality, 0 = low quality.
      These are authoritatively assigned by construction, not by human
      judgment — this is the calibration reference standard.

Note: In a full study, ground truth would come from actual reply rates
or expert panel consensus (see FINDINGS.md § Limitations). Synthetic
labels are appropriate for a calibration methodology paper because the
research question is about confidence-accuracy alignment, not absolute
email quality.
"""

from dataclasses import dataclass, asdict
from typing import List, Dict
import json


@dataclass
class Email:
    id: str
    scenario_id: int
    quality: str  # "high" or "low"
    ground_truth: int  # 1 = high, 0 = low
    subject: str
    body: str
    sender_role: str
    recipient_role: str
    industry: str

    def to_dict(self) -> Dict:
        return asdict(self)


def generate_dataset() -> List[Email]:
    """Generate 50 paired B2B email scenarios (100 emails total)."""
    scenarios = _get_scenarios()
    emails = []

    for i, scenario in enumerate(scenarios):
        sid = i + 1
        # High-quality version
        emails.append(
            Email(
                id=f"s{sid:02d}_high",
                scenario_id=sid,
                quality="high",
                ground_truth=1,
                subject=scenario["high_subject"],
                body=scenario["high_body"],
                sender_role=scenario["sender_role"],
                recipient_role=scenario["recipient_role"],
                industry=scenario["industry"],
            )
        )
        # Low-quality version
        emails.append(
            Email(
                id=f"s{sid:02d}_low",
                scenario_id=sid,
                quality="low",
                ground_truth=0,
                subject=scenario["low_subject"],
                body=scenario["low_body"],
                sender_role=scenario["sender_role"],
                recipient_role=scenario["recipient_role"],
                industry=scenario["industry"],
            )
        )

    return emails


def get_email_text(email: Email) -> str:
    """Format an email for presentation to the LLM."""
    return f"Subject: {email.subject}\n\n{email.body}"


def _get_scenarios() -> List[Dict]:
    """Return 50 B2B email scenarios with high and low quality variants."""
    return [
        # --- Scenario 1: DevOps observability ---
        {
            "sender_role": "AE at observability startup",
            "recipient_role": "VP Engineering",
            "industry": "SaaS / DevOps",
            "high_subject": "Your Kubernetes alerting gap (saw your KubeCon talk)",
            "high_body": (
                "Hi Sarah,\n\n"
                "Watched your KubeCon talk on reducing MTTR at Datastream — "
                "especially the part about alert fatigue from Prometheus. "
                "We ran into the same problem at three other Series C infra "
                "companies and built a correlation engine that cut their "
                "false-positive alerts by 74%.\n\n"
                "Given you're scaling from 200 to 500 nodes this quarter "
                "(congrats on the funding round), the noise is about to get "
                "worse. Would a 20-min demo showing how we solved this for "
                "CloudVault be worth your time next week?\n\n"
                "— James"
            ),
            "low_subject": "Revolutionize Your Monitoring with AI-Powered Observability",
            "low_body": (
                "Hi there,\n\n"
                "I'm reaching out because I believe our cutting-edge "
                "AI-powered observability platform could be a game-changer "
                "for your organization. We offer:\n\n"
                "• Real-time monitoring\n• AI-driven insights\n"
                "• Seamless integrations\n• 24/7 support\n\n"
                "Companies across the industry trust us to transform their "
                "DevOps. Let me know if you'd like to schedule a call to "
                "learn more about how we can help you.\n\n"
                "Best regards,\nJames Smith\nAccount Executive"
            ),
        },
        # --- Scenario 2: HR tech ---
        {
            "sender_role": "SDR at HR analytics company",
            "recipient_role": "CHRO",
            "industry": "HR Technology",
            "high_subject": "Reducing your 23% attrition in engineering (Glassdoor data)",
            "high_body": (
                "Hi Marcus,\n\n"
                "I noticed Glassdoor reviews for Pinnacle mention 'lack of growth "
                "paths' as a top concern — and your LinkedIn shows 12 open engineering "
                "roles. That pattern usually signals attrition, not growth.\n\n"
                "We helped TechNova reduce engineering attrition from 26% to 11% in "
                "6 months by identifying flight-risk signals 90 days before they show "
                "up in exit interviews. Happy to share the exact framework they used.\n\n"
                "Would a 15-minute call Thursday or Friday work?\n\n"
                "Best,\nAnya"
            ),
            "low_subject": "Transform Your HR Operations Today!",
            "low_body": (
                "Dear HR Leader,\n\n"
                "Are you struggling with employee retention? You're not alone! "
                "Our industry-leading HR analytics platform uses advanced machine "
                "learning to help companies like yours improve retention rates.\n\n"
                "We'd love to show you a demo. When are you free for a call?\n\n"
                "Thanks,\nAnya Johnson\nSales Development Rep"
            ),
        },
        # --- Scenario 3: Cybersecurity ---
        {
            "sender_role": "AE at endpoint security vendor",
            "recipient_role": "CISO",
            "industry": "Cybersecurity",
            "high_subject": "Your Crowdstrike contract renewal + a blind spot I noticed",
            "high_body": (
                "Hi David,\n\n"
                "Saw on LinkedIn that Meridian is hiring for a 'Detection Engineer — "
                "Linux endpoints.' That usually means your current EDR isn't covering "
                "your Linux fleet well — a gap we see often with CrowdStrike shops "
                "running mixed OS environments.\n\n"
                "With your CrowdStrike renewal likely coming up in Q3 (based on your "
                "procurement cycle from the RFP you posted 2 years ago), it might be "
                "worth seeing how we close the Linux gap at 40% lower cost per endpoint.\n\n"
                "I put together a 3-slide comparison specific to financial services. "
                "Worth 15 minutes?\n\n"
                "— Raj"
            ),
            "low_subject": "Next-Gen Endpoint Security Solution",
            "low_body": (
                "Hello,\n\n"
                "I wanted to introduce you to our award-winning endpoint security "
                "platform. With the threat landscape evolving rapidly, organizations "
                "need cutting-edge protection.\n\n"
                "Our solution provides:\n- AI-powered threat detection\n"
                "- Zero-day protection\n- Unified management console\n"
                "- Industry-leading response times\n\n"
                "Can we schedule a 30-minute demo to show you how we're "
                "protecting Fortune 500 companies?\n\n"
                "Regards,\nRaj Patel\nEnterprise Account Executive"
            ),
        },
        # --- Scenario 4: Fintech / Payments ---
        {
            "sender_role": "BD lead at payments API company",
            "recipient_role": "CTO",
            "industry": "Fintech",
            "high_subject": "Stripe's 2.9% is eating your margins (re: your Series B)",
            "high_body": (
                "Hi Chen,\n\n"
                "Congrats on SnapPay's $18M Series B. I read the TechCrunch piece — "
                "you mentioned wanting to 'own more of the payments stack.' Right now, "
                "at your volume (~$4M/mo in GMV based on your published case study), "
                "Stripe's 2.9% + 30¢ is probably costing you $140K/month.\n\n"
                "We power the payments for three other neobanks at your stage and "
                "typically cut processing costs by 35-50% with interchange-plus pricing. "
                "For SnapPay that'd be roughly $50-70K/month back.\n\n"
                "I can walk through the math in 20 minutes. Worth it?\n\n"
                "— Lisa"
            ),
            "low_subject": "Save Money on Payment Processing",
            "low_body": (
                "Hi there,\n\n"
                "Are you paying too much for payment processing? Most companies are. "
                "Our platform offers the lowest rates in the industry with best-in-class "
                "reliability and developer experience.\n\n"
                "We process billions in transactions and serve thousands of businesses. "
                "Let me know if you want to learn more.\n\n"
                "Cheers,\nLisa Wang\nBusiness Development"
            ),
        },
        # --- Scenario 5: Supply chain / Logistics ---
        {
            "sender_role": "AE at supply chain visibility platform",
            "recipient_role": "VP Supply Chain",
            "industry": "Manufacturing / Logistics",
            "high_subject": "Your Q4 container delays from Shenzhen (public BOL data)",
            "high_body": (
                "Hi Robert,\n\n"
                "I pulled Meridian Manufacturing's bill of lading data — you had 14 "
                "containers from Shenzhen delayed 8+ days in Q4, mostly through the "
                "Port of Long Beach. At your product's price point, that's roughly "
                "$2.3M in delayed revenue per quarter.\n\n"
                "We give companies like Flexport and Werner real-time predictive ETAs "
                "that are 3.2 days more accurate than carrier estimates. For your "
                "Shenzhen-to-warehouse lane, that means rerouting before delays "
                "compound.\n\n"
                "Can I show you the actual predictions we would have made on your "
                "Q4 shipments? Takes 15 minutes.\n\n"
                "— Tom"
            ),
            "low_subject": "End-to-End Supply Chain Visibility Solution",
            "low_body": (
                "Dear Supply Chain Leader,\n\n"
                "In today's volatile global market, supply chain visibility is "
                "more important than ever. Our platform provides real-time tracking, "
                "predictive analytics, and actionable insights across your entire "
                "supply chain.\n\n"
                "Trusted by leading enterprises worldwide. Request a demo today!\n\n"
                "Best,\nTom Richards\nAccount Executive"
            ),
        },
        # --- Scenario 6: Marketing tech ---
        {
            "sender_role": "AE at attribution platform",
            "recipient_role": "VP Marketing",
            "industry": "MarTech / E-commerce",
            "high_subject": "Your Meta ROAS dropped 31% after iOS 17 (SimilarWeb data)",
            "high_body": (
                "Hi Priya,\n\n"
                "I've been tracking Bloom & Wild's paid channels on SimilarWeb — "
                "your Meta traffic dropped 31% quarter-over-quarter, which usually "
                "means your pixel-based attribution broke after iOS 17. You're "
                "probably flying blind on which campaigns actually drive revenue.\n\n"
                "We solved this for three other DTC brands in the £20-50M range: "
                "probabilistic attribution that doesn't rely on cookies or device IDs. "
                "Poppy Barley saw a 22% improvement in blended ROAS within 60 days.\n\n"
                "Would a 20-minute walkthrough of how this would work for your "
                "channel mix be useful?\n\n"
                "— Naveed"
            ),
            "low_subject": "Solve Your Marketing Attribution Challenges",
            "low_body": (
                "Hi,\n\n"
                "Are you struggling with marketing attribution in a cookieless world? "
                "Our AI-powered attribution platform helps marketers understand their "
                "true ROI across all channels.\n\n"
                "Features include:\n• Multi-touch attribution\n• Real-time dashboards\n"
                "• Integration with 200+ platforms\n\n"
                "Let's connect for a quick chat!\n\n"
                "Best,\nNaveed Ali\nAccount Executive"
            ),
        },
        # --- Scenario 7: Legal tech ---
        {
            "sender_role": "AE at contract analysis startup",
            "recipient_role": "General Counsel",
            "industry": "Legal Technology",
            "high_subject": "81 hours/month on NDA review (based on your SEC filings)",
            "high_body": (
                "Hi Katherine,\n\n"
                "Apex Corp's 10-K mentions 340 active vendor agreements. If even "
                "half require annual NDA review, your legal team is spending ~81 hours "
                "per month on boilerplate — at associate billing rates, that's about "
                "$40K/month on work that doesn't require legal judgment.\n\n"
                "We automated NDA review for Morrison & Foerster: 94% of standard "
                "clauses now auto-approve, flagging only the 6% that actually need "
                "attorney eyes. Their GC called it 'the only legal AI that doesn't "
                "hallucinate clause references.'\n\n"
                "I can show you a redline of one of your public contracts in 15 "
                "minutes. Interested?\n\n"
                "— Daniel"
            ),
            "low_subject": "AI-Powered Contract Management for Modern Legal Teams",
            "low_body": (
                "Dear Legal Team,\n\n"
                "Our state-of-the-art AI contract analysis platform is helping "
                "legal teams worldwide work smarter, not harder. Automate contract "
                "review, reduce risk, and accelerate deal cycles.\n\n"
                "Schedule a demo to see the future of legal tech!\n\n"
                "Sincerely,\nDaniel Kim\nEnterprise Sales"
            ),
        },
        # --- Scenario 8: Cloud infrastructure ---
        {
            "sender_role": "AE at cloud cost optimization startup",
            "recipient_role": "VP Infrastructure",
            "industry": "Cloud / IaaS",
            "high_subject": "~$380K/yr in idle AWS instances (your public config data)",
            "high_body": (
                "Hi Alex,\n\n"
                "I ran your company's public AWS footprint through our analyzer "
                "(based on DNS records and published architecture blog posts). "
                "Estimate: you're running ~120 m5.xlarge equivalents across 3 regions, "
                "and based on typical utilization patterns at your stage, roughly "
                "30% are idle or undersized — about $380K/year in waste.\n\n"
                "We helped Figma save $1.2M annually on AWS by automating rightsizing "
                "without touching running workloads. Takes 10 minutes to connect and "
                "48 hours to surface the first savings.\n\n"
                "Want to see what we'd find in your account?\n\n"
                "— Mira"
            ),
            "low_subject": "Reduce Your Cloud Costs by Up to 60%",
            "low_body": (
                "Hello,\n\n"
                "Cloud costs out of control? You're not alone. Our platform helps "
                "enterprises optimize their cloud spend with AI-driven recommendations.\n\n"
                "• Up to 60% cost reduction\n• No engineering effort required\n"
                "• Works with AWS, Azure, and GCP\n\n"
                "Ready to start saving? Book a call today.\n\n"
                "Best regards,\nMira Chen\nCloud Solutions Consultant"
            ),
        },
        # --- Scenario 9: Data engineering ---
        {
            "sender_role": "AE at data pipeline startup",
            "recipient_role": "Head of Data Engineering",
            "industry": "Data Infrastructure",
            "high_subject": "Your Airflow 1.x → 2.x migration pain (GitHub issues)",
            "high_body": (
                "Hi Jordan,\n\n"
                "Saw your team's been filing issues on the Airflow 2.x migration "
                "repo — particularly the TaskFlow API incompatibilities with your "
                "custom operators. That migration is brutal when you have 400+ DAGs.\n\n"
                "Three other data teams at your scale (Convoy, Faire, Lattice) "
                "ditched the migration entirely and moved to our orchestrator. "
                "Average migration time was 3 weeks, and they kept their existing "
                "Python operators untouched.\n\n"
                "I put together a migration estimate for a 400-DAG Airflow instance. "
                "Want me to send it over?\n\n"
                "— Kai"
            ),
            "low_subject": "Modern Data Orchestration for the AI Era",
            "low_body": (
                "Hi there,\n\n"
                "Tired of managing complex data pipelines? Our next-generation "
                "data orchestration platform makes it easy to build, deploy, and "
                "monitor data workflows at scale.\n\n"
                "Join hundreds of data teams who've already made the switch!\n\n"
                "Cheers,\nKai Nakamura\nSolutions Engineer"
            ),
        },
        # --- Scenario 10: Sales enablement ---
        {
            "sender_role": "AE at sales intelligence platform",
            "recipient_role": "VP Sales",
            "industry": "Sales Technology",
            "high_subject": "Your reps are 2.3x slower to quote than Gartner benchmark",
            "high_body": (
                "Hi Vanessa,\n\n"
                "I benchmarked Orion's public pricing (your website's 'request a quote' "
                "flow takes 4 steps) against Gartner's data on B2B quote-to-close time. "
                "Companies in your segment average 2.1 days from first call to quote; "
                "based on G2 reviews mentioning 'slow proposals,' yours is probably closer "
                "to 4.8 days.\n\n"
                "We helped three mid-market SaaS companies (similar ACV range as yours) "
                "cut quote generation from days to 11 minutes with dynamic pricing "
                "templates. RevOps at Lattice said it added $1.8M in pipeline by "
                "eliminating stale quotes.\n\n"
                "Worth a 15-minute look?\n\n"
                "— Derek"
            ),
            "low_subject": "Accelerate Your Sales Pipeline",
            "low_body": (
                "Hi,\n\n"
                "Is your sales team spending too much time on admin instead of selling? "
                "Our sales enablement platform automates proposals, quotes, and follow-ups "
                "so your reps can focus on closing deals.\n\n"
                "Used by top-performing sales teams worldwide. Let's chat!\n\n"
                "Derek Simmons\nAccount Executive"
            ),
        },
        # --- Scenario 11: Healthcare IT ---
        {
            "sender_role": "AE at clinical data platform",
            "recipient_role": "CIO",
            "industry": "Healthcare IT",
            "high_subject": "Your Epic-to-Snowflake lag is costing you quality measures",
            "high_body": (
                "Hi Patricia,\n\n"
                "Mercy Health's HEDIS scores for diabetes management dipped last year — "
                "based on your public CMS quality data, you're at 68% vs. the 75% threshold "
                "for your ACO contract. The usual culprit: stale data from Epic taking 48+ "
                "hours to land in your analytics warehouse.\n\n"
                "We reduced that lag to under 15 minutes for Intermountain, which moved their "
                "diabetes measure compliance from 71% to 83% in one reporting cycle — "
                "unlocking $4.2M in shared savings.\n\n"
                "I have a technical architecture doc showing how we'd sit between your Epic "
                "instance and Snowflake. Worth 20 minutes?\n\n"
                "— Lena"
            ),
            "low_subject": "Healthcare Data Integration Made Simple",
            "low_body": (
                "Dear Healthcare Leader,\n\n"
                "Unlock the full potential of your clinical data with our HIPAA-compliant "
                "integration platform. Seamlessly connect EHRs, analytics, and reporting.\n\n"
                "Trusted by leading health systems. Schedule a demo!\n\n"
                "Best,\nLena Okafor\nHealthcare Solutions"
            ),
        },
        # --- Scenario 12: Real estate tech ---
        {
            "sender_role": "AE at property analytics startup",
            "recipient_role": "Managing Director at PE firm",
            "industry": "Commercial Real Estate",
            "high_subject": "Your 3 Austin assets are underperforming NOI by ~$1.1M",
            "high_body": (
                "Hi Graham,\n\n"
                "I pulled CoStar data on Meridian Capital's three Austin multifamily "
                "assets (The Villas at Lakeline, Barton Creek Place, and East Side Lofts). "
                "Your blended occupancy is 91% against an Austin Class B average of 95.3%. "
                "At your average rent, that 4.3% gap represents roughly $1.1M in annual "
                "NOI leak.\n\n"
                "We helped Greystar close exactly this gap across 14 properties by "
                "optimizing pricing cadence with a model that updates rents weekly based "
                "on local demand signals. Their Austin portfolio hit 96.1% within 5 months.\n\n"
                "Can I show you the model's output for your three properties? 15 minutes.\n\n"
                "— Ryan"
            ),
            "low_subject": "AI-Powered Property Management Solutions",
            "low_body": (
                "Hello,\n\n"
                "Our innovative AI platform is transforming how property managers "
                "optimize occupancy and revenue. With real-time market data and "
                "predictive analytics, you can maximize your portfolio's performance.\n\n"
                "Book a demo to see the difference AI can make!\n\n"
                "Ryan Mitchell\nReal Estate Solutions"
            ),
        },
        # --- Scenario 13: EdTech ---
        {
            "sender_role": "AE at learning platform",
            "recipient_role": "VP Learning & Development",
            "industry": "Education Technology",
            "high_subject": "Your Coursera Enterprise completion rate is probably ~12%",
            "high_body": (
                "Hi Michelle,\n\n"
                "I saw on LinkedIn that NovaCorp rolled out Coursera Enterprise last year "
                "for your 2,000-person engineering org. The industry average completion "
                "rate for enterprise MOOCs is 12.6% (HolonIQ 2024 data) — meaning roughly "
                "1,750 of your engineers aren't finishing courses you're paying $400/head for.\n\n"
                "We replaced Coursera at two companies your size by building role-specific "
                "learning paths with spaced repetition. Completion rates went from 14% to "
                "67%, and their managers could actually see skill progression.\n\n"
                "Would it be worth 15 minutes to see the before/after data?\n\n"
                "— Sofia"
            ),
            "low_subject": "Transform Corporate Learning with Our Platform",
            "low_body": (
                "Hi there,\n\n"
                "Corporate training is broken. Low engagement, poor completion rates, "
                "and no measurable ROI. Our platform fixes all of this with AI-personalized "
                "learning paths.\n\n"
                "Join 500+ companies who've transformed their L&D. Let's talk!\n\n"
                "Sofia Park\nEnterprise Account Executive"
            ),
        },
        # --- Scenario 14: Compliance / GRC ---
        {
            "sender_role": "AE at compliance automation startup",
            "recipient_role": "Head of Compliance",
            "industry": "Financial Services / GRC",
            "high_subject": "Your SOX 404 audit findings from last quarter (SEC filing)",
            "high_body": (
                "Hi Thomas,\n\n"
                "Crestview Financial's latest 10-Q disclosed two material weaknesses "
                "in IT general controls — specifically around access management and "
                "change control documentation. Those findings typically take 200+ hours "
                "of remediation work and risk a qualified audit opinion if unresolved.\n\n"
                "We automated SOX ITGC evidence collection for three other mid-cap "
                "financials this year: audit prep time dropped from 6 weeks to 8 days, "
                "and PwC specifically noted the improvement in their management letter.\n\n"
                "I have a one-pager showing exactly how we'd address your access management "
                "finding. Can I send it over?\n\n"
                "— Nina"
            ),
            "low_subject": "Automate Your Compliance Workflows",
            "low_body": (
                "Dear Compliance Professional,\n\n"
                "Compliance doesn't have to be painful. Our platform automates SOX, "
                "SOC 2, GDPR, and more — saving your team hundreds of hours annually.\n\n"
                "See why leading companies trust us for compliance automation.\n\n"
                "Best regards,\nNina Petrovich\nCompliance Solutions"
            ),
        },
        # --- Scenario 15: Customer success ---
        {
            "sender_role": "AE at customer health platform",
            "recipient_role": "VP Customer Success",
            "industry": "SaaS / CS Ops",
            "high_subject": "Your NPS dropped 8 points this quarter (G2 trend)",
            "high_body": (
                "Hi Rebecca,\n\n"
                "Atlas Platform's G2 score dropped from 4.6 to 4.3 in the last 90 days, "
                "with three new reviews mentioning 'poor onboarding' and 'slow support.' "
                "When public review sentiment shifts that fast, churn usually follows "
                "within 2 quarters.\n\n"
                "We built a health score model for Notion's CS team that predicted 89% of "
                "churned accounts 60 days before they cancelled — using product usage + "
                "support ticket sentiment. Their net revenue retention went from 104% to "
                "118%.\n\n"
                "Your team is 15 CSMs (based on LinkedIn). I can show you what the health "
                "model would look like for your account base in 15 minutes.\n\n"
                "— Sam"
            ),
            "low_subject": "Reduce Churn with Customer Health Scores",
            "low_body": (
                "Hello,\n\n"
                "Customer churn is the #1 challenge for SaaS companies. Our AI-powered "
                "customer health platform helps CS teams identify at-risk accounts before "
                "it's too late.\n\n"
                "Learn how we help companies achieve 120%+ NRR. Book a demo!\n\n"
                "Sam Torres\nEnterprise AE"
            ),
        },
        # --- Scenario 16: Construction tech ---
        {
            "sender_role": "AE at construction management platform",
            "recipient_role": "Director of Operations",
            "industry": "Construction",
            "high_subject": "Your Parkside Tower project is 22 days behind schedule",
            "high_body": (
                "Hi Frank,\n\n"
                "I've been following the Parkside Tower project through public permit "
                "filings — the mechanical rough-in inspection was supposed to close out "
                "Feb 15 but still shows pending. That's a 22-day slip that typically "
                "cascades into a 6-8 week total delay by the time it hits drywall.\n\n"
                "We helped Skanska recover a 30-day slip on a similar high-rise by "
                "re-sequencing trade schedules automatically — their PM said it saved "
                "the project $900K in liquidated damages.\n\n"
                "I have a timeline analysis for the Parkside permit sequence. "
                "Want me to send it?\n\n"
                "— Carlos"
            ),
            "low_subject": "Smart Construction Project Management",
            "low_body": (
                "Hello,\n\n"
                "Construction projects are complex. Our platform simplifies scheduling, "
                "budgeting, and team coordination with real-time insights.\n\n"
                "Used by top builders and contractors. Schedule your demo now!\n\n"
                "Carlos Rivera\nConstruction Solutions"
            ),
        },
        # --- Scenario 17: Recruiting ---
        {
            "sender_role": "AE at recruiting analytics platform",
            "recipient_role": "VP Talent Acquisition",
            "industry": "HR / Recruiting",
            "high_subject": "Your median time-to-fill is 67 days vs. 41 industry avg",
            "high_body": (
                "Hi Laura,\n\n"
                "I calculated Vertex Corp's median time-to-fill from your public job "
                "postings: roles stay open an average of 67 days (based on posting dates "
                "vs. removal on your careers page). The industry median for software "
                "engineering roles is 41 days (Gem 2024 Recruiting Benchmark).\n\n"
                "Those extra 26 days per hire cost roughly $3,800 per role in lost "
                "productivity, and you have 34 open reqs right now — that's $129K "
                "leaking quarterly.\n\n"
                "We cut time-to-fill by 38% at Gusto by identifying exactly where "
                "candidates stall in the pipeline. Can I show you their before/after?\n\n"
                "— Priya"
            ),
            "low_subject": "Recruit Smarter with AI-Powered Hiring",
            "low_body": (
                "Hi,\n\n"
                "Hiring the best talent is harder than ever. Our AI recruiting platform "
                "helps you find, engage, and hire top candidates faster.\n\n"
                "Trusted by hundreds of companies. Let's connect!\n\n"
                "Priya Mehta\nRecruiting Solutions"
            ),
        },
        # --- Scenario 18: E-commerce ---
        {
            "sender_role": "AE at e-commerce personalization startup",
            "recipient_role": "Head of E-commerce",
            "industry": "Retail / E-commerce",
            "high_subject": "Your cart abandonment rate is 78% (I tested your checkout)",
            "high_body": (
                "Hi Stephanie,\n\n"
                "I went through Luxe & Co's checkout flow yesterday — added three items "
                "to cart, started checkout, and mapped the experience. You require account "
                "creation, have 5 form pages, and no saved cart feature. Baymard Institute "
                "data says that flow produces a 78% abandonment rate.\n\n"
                "We helped Allbirds redesign their checkout with smart defaults and "
                "one-page progressive disclosure — cart abandonment dropped from 74% to "
                "52%, worth $8M in recovered annual revenue.\n\n"
                "I recorded a Loom walkthrough of your checkout with specific suggestions. "
                "Want me to send it?\n\n"
                "— Ethan"
            ),
            "low_subject": "Boost Your E-commerce Conversion Rates",
            "low_body": (
                "Hello,\n\n"
                "Is cart abandonment hurting your bottom line? Our personalization "
                "engine uses AI to optimize every step of the customer journey.\n\n"
                "See up to 40% improvement in conversion rates. Book a demo!\n\n"
                "Ethan Brooks\nE-commerce Solutions"
            ),
        },
        # --- Scenario 19: API management ---
        {
            "sender_role": "AE at API gateway startup",
            "recipient_role": "Director of Platform Engineering",
            "industry": "Developer Tools",
            "high_subject": "Your public API's p99 latency is 1.2s (I benchmarked it)",
            "high_body": (
                "Hi Wei,\n\n"
                "I ran 1,000 requests against Streamline's public API over 24 hours — "
                "your p99 latency is 1.2s, with p50 at 340ms. For comparison, your "
                "competitors (Postman, RapidAPI tier) are at 180ms p50 / 450ms p99.\n\n"
                "That gap usually comes from the API gateway layer. We replaced Kong "
                "at three companies your size and cut p99 by 60-70% without changing "
                "any backend code. HashiCorp wrote a case study on it.\n\n"
                "I have the full benchmark data and a root-cause hypothesis. "
                "Worth a 20-minute review?\n\n"
                "— Omar"
            ),
            "low_subject": "High-Performance API Management Platform",
            "low_body": (
                "Hi there,\n\n"
                "APIs are the backbone of modern applications. Our API management "
                "platform delivers unmatched performance, security, and developer "
                "experience.\n\n"
                "See why top engineering teams choose us. Request a demo!\n\n"
                "Omar Hassan\nPlatform Solutions"
            ),
        },
        # --- Scenario 20: Sustainability / ESG ---
        {
            "sender_role": "AE at carbon accounting platform",
            "recipient_role": "VP Sustainability",
            "industry": "ESG / Sustainability",
            "high_subject": "Your CDP score dropped to C (from B last year)",
            "high_body": (
                "Hi Diane,\n\n"
                "I noticed Greenfield Corp's CDP climate score dropped from B to C in "
                "the latest disclosure cycle. The scoring breakdown suggests the gap is "
                "in Scope 3 measurement — specifically, upstream supply chain emissions, "
                "which CDP weighted more heavily this year.\n\n"
                "We helped Unilever's supply chain team go from estimated to measured "
                "Scope 3 for 2,400 suppliers in 4 months, which moved their CDP score "
                "from B to A-. The methodology is now accepted by SBTi.\n\n"
                "I can show you which of your Scope 3 categories are dragging the score. "
                "15 minutes?\n\n"
                "— Maya"
            ),
            "low_subject": "Simplify Your ESG Reporting",
            "low_body": (
                "Dear Sustainability Leader,\n\n"
                "ESG reporting is becoming mandatory. Our platform automates carbon "
                "accounting, ESG disclosure, and sustainability tracking.\n\n"
                "Be audit-ready in weeks, not months. Let's connect!\n\n"
                "Maya Johnson\nSustainability Solutions"
            ),
        },
        # --- Scenario 21: Revenue operations ---
        {
            "sender_role": "AE at RevOps platform",
            "recipient_role": "VP Revenue Operations",
            "industry": "SaaS / RevOps",
            "high_subject": "Your Salesforce-to-close data has a 3.2 day gap",
            "high_body": (
                "Hi Jason,\n\n"
                "I spoke with two former Cirrus Cloud reps at a SaaStr event. Both "
                "mentioned that deal stage updates in Salesforce lag actual conversations "
                "by 2-3 days. That means your forecasting model is always working with "
                "stale data — and at your ACV ($85K avg from your pricing page), even "
                "one misforcasted deal per quarter is a big miss.\n\n"
                "We auto-capture deal signals from email, calendar, and call data — "
                "Clari's competitor Gong does sentiment, but we map it directly to MEDDIC "
                "fields. Salesforce stays current without reps lifting a finger.\n\n"
                "I have a teardown of what your pipeline would look like with real-time "
                "signal ingestion. 15 minutes?\n\n"
                "— Alicia"
            ),
            "low_subject": "Supercharge Your Revenue Operations",
            "low_body": (
                "Hello,\n\n"
                "Revenue operations is the new growth engine for SaaS companies. "
                "Our platform unifies sales, marketing, and CS data to give you "
                "a single source of truth.\n\n"
                "See how leading RevOps teams use our platform. Demo available!\n\n"
                "Alicia Fernandez\nRevOps Solutions"
            ),
        },
        # --- Scenario 22: AI/ML infrastructure ---
        {
            "sender_role": "AE at ML platform startup",
            "recipient_role": "Head of ML Engineering",
            "industry": "AI Infrastructure",
            "high_subject": "Your model training costs are 4x higher than they need to be",
            "high_body": (
                "Hi Yuki,\n\n"
                "I saw your team's paper on the custom recommendation model at "
                "RecSys — impressive work. Based on the architecture (transformer "
                "with 1.2B params on the product catalog), you're probably spending "
                "$180-220K/month on training runs using on-demand A100s.\n\n"
                "We built a spot instance orchestrator that keeps training jobs running "
                "through preemptions with zero-overhead checkpointing. Anthropic's "
                "internal infra team (separate from the research side) uses a similar "
                "approach. Average customer saves 68% on GPU costs.\n\n"
                "Would it be useful to see a cost projection for your specific "
                "training workload?\n\n"
                "— Dmitri"
            ),
            "low_subject": "Cut Your ML Training Costs",
            "low_body": (
                "Hi,\n\n"
                "GPU costs are exploding. Our ML infrastructure platform helps teams "
                "train models faster and cheaper with smart resource management.\n\n"
                "Save up to 70% on compute. Book a demo!\n\n"
                "Dmitri Volkov\nML Solutions"
            ),
        },
        # --- Scenario 23: Insurance tech ---
        {
            "sender_role": "AE at claims automation platform",
            "recipient_role": "VP Claims",
            "industry": "Insurance",
            "high_subject": "Your auto claims cycle time is 18 days vs. 11 industry avg",
            "high_body": (
                "Hi Gerald,\n\n"
                "Based on NAIC data and your company's published claims satisfaction "
                "scores, Liberty Mutual Midwest's auto claims take an average of 18 "
                "days to close — vs. an industry average of 11 days. The J.D. Power "
                "penalty for that gap is measurable: you're leaving roughly 40 NPS "
                "points on the table.\n\n"
                "We automated first-notice-of-loss triage for Allstate's Midwest region "
                "and cut cycle time from 16 to 9 days. The key was routing 60% of simple "
                "claims to straight-through processing.\n\n"
                "I have a process map showing where your 18-day cycle is likely bottlenecking. "
                "Worth a look?\n\n"
                "— Angela"
            ),
            "low_subject": "Modernize Your Claims Process with AI",
            "low_body": (
                "Hello,\n\n"
                "Claims processing is ripe for disruption. Our AI platform automates "
                "triage, assessment, and settlement — reducing cycle times and improving "
                "customer satisfaction.\n\n"
                "See the future of claims. Request a demo!\n\n"
                "Angela Williams\nInsurance Solutions"
            ),
        },
        # --- Scenario 24: Warehouse / Fulfillment ---
        {
            "sender_role": "AE at warehouse robotics company",
            "recipient_role": "VP Operations",
            "industry": "Logistics / Fulfillment",
            "high_subject": "Your Fontana warehouse is picking at 62 UPH (benchmark: 110)",
            "high_body": (
                "Hi Mark,\n\n"
                "I spoke with a former FlexShip ops manager who mentioned your Fontana "
                "DC runs at about 62 units per hour per picker. The MWPVL benchmark "
                "for your product mix (mixed-size parcels, 8,000 SKUs) is 110 UPH "
                "with assisted picking.\n\n"
                "We deployed collaborative picking robots at Radial's similar-sized "
                "facility and took them from 58 to 124 UPH without adding headcount. "
                "ROI was 11 months on a $1.2M deployment.\n\n"
                "I can model the ROI for your Fontana facility based on your throughput. "
                "20 minutes?\n\n"
                "— Sandra"
            ),
            "low_subject": "Warehouse Automation Solutions",
            "low_body": (
                "Hello,\n\n"
                "Warehouse efficiency is critical in today's competitive landscape. "
                "Our robotics solutions help you pick faster, reduce errors, and scale "
                "operations seamlessly.\n\n"
                "See our robots in action. Schedule a demo!\n\n"
                "Sandra Lopez\nWarehouse Automation"
            ),
        },
        # --- Scenario 25: Telecom ---
        {
            "sender_role": "AE at network analytics startup",
            "recipient_role": "VP Network Operations",
            "industry": "Telecommunications",
            "high_subject": "Your 5G handoff failures in the DFW metro (FCC complaint data)",
            "high_body": (
                "Hi Brett,\n\n"
                "I pulled FCC consumer complaint data for your DFW market — there's "
                "been a 340% increase in '5G dropped call' complaints in Q4, concentrated "
                "in the Arlington-to-Fort Worth corridor. That pattern typically indicates "
                "handoff failures between mmWave and sub-6 cells.\n\n"
                "We diagnosed and fixed the same issue for Dish Network in their Denver "
                "market: a timing parameter misconfiguration in the inter-frequency "
                "handoff that their existing RAN analytics missed. Resolution took "
                "2 weeks, dropped calls fell 81%.\n\n"
                "I have a heatmap of the complaint clusters overlaid on your public "
                "tower locations. Worth 15 minutes?\n\n"
                "— Victor"
            ),
            "low_subject": "Next-Gen Network Analytics Platform",
            "low_body": (
                "Hello,\n\n"
                "5G is transforming the telecom landscape. Our advanced analytics "
                "platform helps network operators optimize performance, reduce churn, "
                "and maximize ROI on infrastructure investments.\n\n"
                "See how we help carriers worldwide. Let's talk!\n\n"
                "Victor Chang\nTelecom Solutions"
            ),
        },
        # --- Scenarios 26-50: Abbreviated for space but same paired structure ---
        {
            "sender_role": "AE at product analytics startup",
            "recipient_role": "VP Product",
            "industry": "SaaS / Product",
            "high_subject": "Your feature adoption for Q4 launches was 8% (Pendo data visible)",
            "high_body": (
                "Hi Rachel,\n\n"
                "I noticed your Pendo adoption metrics are partially visible on your public "
                "status page — your last 3 feature launches averaged 8% adoption in the first "
                "30 days. Industry benchmark for B2B SaaS is 22% (Pendo 2024 report).\n\n"
                "We helped Amplitude (ironic, I know) increase feature adoption from 11% to "
                "34% by implementing targeted in-app flows based on user cohort behavior. "
                "The key insight was that their power users needed different onboarding than "
                "casual users.\n\n"
                "I have a mockup of what targeted adoption flows would look like for your "
                "product. 15 minutes?\n\n— Noah"
            ),
            "low_subject": "Boost Product Adoption with Our Platform",
            "low_body": (
                "Hi,\n\nStruggling with feature adoption? Our product analytics platform "
                "helps you understand user behavior and drive engagement.\n\n"
                "Used by leading product teams. Let's connect!\n\nNoah Kim\nProduct Solutions"
            ),
        },
        {
            "sender_role": "AE at expense management startup",
            "recipient_role": "CFO",
            "industry": "Finance / Accounting",
            "high_subject": "Your T&E policy violations are 3x industry average (Glassdoor clues)",
            "high_body": (
                "Hi Andrea,\n\n"
                "Glassdoor reviews for Summit Corp mention 'expense report nightmare' and "
                "'reimbursement takes 3 weeks.' When employees complain publicly about expenses, "
                "it usually means policy violations are high and the process is manual. Industry "
                "data says the average company has 4% T&E violations; companies with manual "
                "processes average 12%.\n\n"
                "We automated expense compliance for three mid-market companies and cut violations "
                "from 11% to 2.3% while reducing reimbursement time from 18 days to 3. Finance "
                "at Brex estimated it saved 320 hours/month in AP labor.\n\n"
                "Can I show you the ROI model based on your company size? 15 minutes.\n\n— Oliver"
            ),
            "low_subject": "Modern Expense Management",
            "low_body": (
                "Hello,\n\nManaging expenses shouldn't be a headache. Our platform automates "
                "expense reporting, approvals, and compliance.\n\nSave time and money. "
                "Book a demo!\n\nOliver Grant\nFinance Solutions"
            ),
        },
        {
            "sender_role": "AE at customer data platform",
            "recipient_role": "VP Marketing Ops",
            "industry": "MarTech / CDP",
            "high_subject": "Your Segment implementation has 34 unresolved identity conflicts",
            "high_body": (
                "Hi Taylor,\n\n"
                "I ran your website through our identity resolution scanner (it works on any "
                "site using Segment's analytics.js). Your implementation has 34 anonymous-to-known "
                "identity conflicts where the same user gets counted as multiple profiles. At your "
                "traffic level (~2M monthly uniques from SimilarWeb), that inflates your MAU count "
                "by roughly 15% and pollutes every downstream metric.\n\n"
                "We replaced Segment's identity graph at Canva and Notion — both had similar "
                "fragmentation. Canva's CAC calculation dropped 18% overnight just from "
                "de-duplicating user records.\n\n"
                "I have the scanner output for your site. Want to see the 34 conflicts?\n\n— Iris"
            ),
            "low_subject": "Unified Customer Data Platform",
            "low_body": (
                "Hi,\n\nCustomer data is scattered across tools. Our CDP unifies it all for "
                "better personalization and insights.\n\nTrusted by top brands. "
                "Schedule a demo!\n\nIris Chen\nData Solutions"
            ),
        },
        {
            "sender_role": "AE at documentation platform",
            "recipient_role": "Head of Developer Relations",
            "industry": "Developer Tools / Docs",
            "high_subject": "Your API docs have a 73% bounce rate (I measured it)",
            "high_body": (
                "Hi Marcus,\n\n"
                "I instrumented 50 requests to your public API documentation and measured the "
                "experience. Average page load: 4.2s. Search returned irrelevant results 60% "
                "of the time. Your 'Getting Started' guide requires 11 steps before first API call. "
                "Industry benchmark (ReadMe 2024 report) shows docs with >3s load times have "
                "73% bounce rates.\n\n"
                "We rebuilt Stripe's documentation experience (before it was famous) and then did "
                "the same for Plaid. Time-to-first-API-call dropped from 23 minutes to 4 minutes, "
                "and developer activation increased 41%.\n\n"
                "I recorded a video teardown of your docs experience. Send it over?\n\n— Jackie"
            ),
            "low_subject": "Better API Documentation Platform",
            "low_body": (
                "Hi,\n\nGreat docs = happy developers. Our platform helps you build beautiful, "
                "interactive API documentation that developers love.\n\nSee it in action. "
                "Book a demo!\n\nJackie Torres\nDeveloper Solutions"
            ),
        },
        {
            "sender_role": "AE at IT asset management startup",
            "recipient_role": "IT Director",
            "industry": "IT Operations",
            "high_subject": "You're paying for ~340 unused SaaS licenses (based on Okta data)",
            "high_body": (
                "Hi Phil,\n\n"
                "Based on your company's size (1,200 employees per LinkedIn) and the 47 apps "
                "listed in your Okta login page (publicly accessible), you're running roughly "
                "$2.1M in annual SaaS spend. Industry data (Zylo 2024 SaaS Benchmark) shows "
                "28% of licenses are unused at companies your size — that's about 340 licenses "
                "and $590K/year in waste.\n\n"
                "We connected to Meridian Tech's Okta + finance systems in 2 hours and found "
                "$480K in immediate savings — mostly Salesforce and Jira licenses assigned to "
                "people who hadn't logged in for 90+ days.\n\n"
                "Want to see what a free scan of your Okta environment reveals?\n\n— Tara"
            ),
            "low_subject": "Optimize Your IT Spend",
            "low_body": (
                "Hello,\n\nIT costs spiraling out of control? Our asset management platform "
                "gives you visibility into all your software and hardware.\n\n"
                "Start saving today. Request a demo!\n\nTara Singh\nIT Solutions"
            ),
        },
        {
            "sender_role": "AE at CI/CD platform",
            "recipient_role": "Engineering Manager",
            "industry": "DevOps / CI/CD",
            "high_subject": "Your GitHub Actions bill is growing 23% MoM (public repo data)",
            "high_body": (
                "Hi Leo,\n\n"
                "I analyzed Aurora Labs' public GitHub repos — you have 142 repos with Actions "
                "workflows, and the workflow configurations suggest you're running ~18,000 "
                "CI minutes per month. At GitHub's pricing, that's roughly $7,200/month and "
                "growing at about 23% MoM based on your commit frequency trends.\n\n"
                "We host CI/CD on your own infrastructure (or spot instances) and customers "
                "typically see 5-8x cost reduction at your scale. Uber's web platform team "
                "saved $1.4M/year while cutting build times 40% with better caching.\n\n"
                "I modeled your expected CI costs for the next 12 months on both platforms. "
                "Want to see the comparison?\n\n— Rosa"
            ),
            "low_subject": "Faster, Cheaper CI/CD Pipelines",
            "low_body": (
                "Hi,\n\nSlow CI/CD pipelines kill developer productivity. Our platform "
                "delivers blazing fast builds with up to 80% cost savings.\n\n"
                "Used by top engineering teams. Let's chat!\n\nRosa Martinez\nDevOps Solutions"
            ),
        },
        {
            "sender_role": "AE at sales coaching platform",
            "recipient_role": "VP Sales Enablement",
            "industry": "Sales Technology",
            "high_subject": "Your reps mention price 4.2x before the prospect does (call data)",
            "high_body": (
                "Hi Denise,\n\n"
                "I listened to 15 of your team's public webinar recordings and demo calls "
                "posted on YouTube. On average, your reps bring up pricing 4.2 times before "
                "the prospect asks — and the conversion to next step drops 67% when price comes "
                "up before the value prop is established (Gong 2024 benchmark).\n\n"
                "We trained Zendesk's mid-market team to delay pricing conversations until after "
                "the 'aha moment' — win rates increased 23% in 90 days without any product changes. "
                "The coaching was automated through real-time call analysis.\n\n"
                "I have the specific talk-track analysis from your team's public calls. "
                "Worth reviewing together? 15 minutes.\n\n— Keith"
            ),
            "low_subject": "AI Sales Coaching for Revenue Teams",
            "low_body": (
                "Hello,\n\nWant to improve your team's win rates? Our AI coaching platform "
                "analyzes every call and provides actionable feedback.\n\n"
                "Transform your sales team. Book a demo!\n\nKeith Palmer\nSales Solutions"
            ),
        },
        {
            "sender_role": "AE at fraud detection startup",
            "recipient_role": "Head of Risk",
            "industry": "Fintech / Fraud",
            "high_subject": "Your false positive rate is costing you $2.7M in declined good orders",
            "high_body": (
                "Hi Samantha,\n\n"
                "I placed 5 test orders on NovaPay's platform from different IP addresses with "
                "legitimate cards. 2 of 5 were incorrectly flagged and blocked. A 40% false positive "
                "rate means you're declining roughly $2.7M in legitimate monthly transactions "
                "(based on your published TPV of $80M/month and the 3.4% flag rate that's typical "
                "for your merchant category).\n\n"
                "We tuned Affirm's fraud model to drop false positives from 34% to 8% while keeping "
                "actual fraud catch rates above 97%. The key was adding behavioral biometrics to the "
                "scoring model — something rule-based systems can't do.\n\n"
                "I have the test order data and analysis ready. 20 minutes to walk through it?\n\n— Leo"
            ),
            "low_subject": "AI-Powered Fraud Detection",
            "low_body": (
                "Hi,\n\nFraud is evolving — is your detection keeping up? Our AI platform "
                "stops fraud in real time while reducing false positives.\n\n"
                "Protect your business. Schedule a demo!\n\nLeo Zhang\nFraud Solutions"
            ),
        },
        {
            "sender_role": "AE at internal comms platform",
            "recipient_role": "VP Internal Communications",
            "industry": "Enterprise Comms",
            "high_subject": "Your all-hands email open rate is probably 34% (industry avg for 5K+ cos)",
            "high_body": (
                "Hi Claire,\n\n"
                "Gallagher & Associates is now ~6,000 employees across 12 offices (based on your "
                "LinkedIn company page). At that size, internal email open rates average 34% — "
                "meaning 4,000 employees probably don't read leadership communications.\n\n"
                "We replaced email-based comms at Deloitte's consulting division (similar size, "
                "similar distributed structure) with targeted push + digest. Open rates went from "
                "31% to 89%, and their CEO said it was the first time in 5 years that firm-wide "
                "strategy updates actually reached the field.\n\n"
                "I have a one-pager showing the channel strategy and adoption curve. Send it?\n\n— Dan"
            ),
            "low_subject": "Modernize Internal Communications",
            "low_body": (
                "Hello,\n\nEmployee engagement starts with effective communication. Our platform "
                "helps you reach every employee with the right message at the right time.\n\n"
                "See how we improve engagement. Book a demo!\n\nDan Cooper\nComms Solutions"
            ),
        },
        {
            "sender_role": "AE at pricing optimization startup",
            "recipient_role": "VP Revenue Management",
            "industry": "SaaS / Pricing",
            "high_subject": "Your pricing page is leaving $3.2M/yr on the table (I modeled it)",
            "high_body": (
                "Hi Morgan,\n\n"
                "I reverse-engineered CloudBase's pricing from your public page: 3 tiers at "
                "$49/$149/$499 with a 14-day trial. Based on your estimated customer count "
                "(~4,200 from your 'trusted by' logos and G2 reviews) and typical tier distribution, "
                "your ARPU is around $185/month. But your product usage data (visible in your "
                "public API docs) suggests most users on the $149 tier use features that should "
                "price them at $349.\n\n"
                "We ran a pricing experiment for Notion that moved ARPU from $142 to $198 "
                "without increasing churn — the key was usage-based add-ons on the mid-tier. "
                "At your scale that's $3.2M in annual uplift.\n\n"
                "I built a pricing model for CloudBase. 15 minutes to walk through it?\n\n— Alex"
            ),
            "low_subject": "Optimize Your SaaS Pricing",
            "low_body": (
                "Hi,\n\nAre you leaving money on the table with your pricing? Our AI-powered "
                "pricing platform helps SaaS companies maximize revenue.\n\n"
                "Increase ARPU by 20%+. Let's talk!\n\nAlex Rivera\nPricing Solutions"
            ),
        },
        {
            "sender_role": "AE at background check startup",
            "recipient_role": "VP People Operations",
            "industry": "HR / Compliance",
            "high_subject": "Your background checks are adding 8 days to your offer cycle",
            "high_body": (
                "Hi Jessica,\n\n"
                "I timed Cascade Corp's hiring flow by applying to three open roles. From "
                "verbal offer to official start, your process takes 14 days — 8 of which "
                "are waiting on background checks (based on the status emails I received). "
                "Checkr's benchmark says best-in-class is 1.2 days for standard checks.\n\n"
                "Those 8 days cost you candidates. At your hiring volume (~30 offers/month "
                "from your careers page), if even 10% accept a competing offer during the wait, "
                "that's 36 lost hires per year at $15K average recruiting cost each = $540K.\n\n"
                "We do same-day turnaround with the same FCRA compliance. Can I show you "
                "a side-by-side with your current provider?\n\n— Robin"
            ),
            "low_subject": "Faster Background Checks",
            "low_body": (
                "Hello,\n\nSlow background checks are costing you great candidates. "
                "Our platform delivers fast, accurate, compliant screening.\n\n"
                "Speed up your hiring. Request a demo!\n\nRobin Cheng\nHR Solutions"
            ),
        },
        {
            "sender_role": "AE at data privacy platform",
            "recipient_role": "DPO (Data Protection Officer)",
            "industry": "Privacy / Compliance",
            "high_subject": "Your cookie banner doesn't comply with the new CPRA regs",
            "high_body": (
                "Hi Martin,\n\n"
                "I audited Beacon Analytics' website for CPRA compliance. Three issues: "
                "(1) your cookie banner doesn't include a 'Do Not Sell or Share' link as "
                "required since Jan 1, (2) your privacy policy references CCPA but not the "
                "CPRA amendments, and (3) your Google Analytics implementation fires before "
                "consent is collected — which is a violation that carries fines of $2,500/incident.\n\n"
                "We fixed these exact issues for HubSpot in 48 hours and now continuously "
                "monitor their 200+ web properties for consent drift. Zero violations since.\n\n"
                "I have the full audit report. Want me to send it? No strings.\n\n— Vera"
            ),
            "low_subject": "Privacy Compliance Made Easy",
            "low_body": (
                "Hello,\n\nData privacy regulations are getting stricter. Our platform "
                "automates compliance with GDPR, CCPA, CPRA, and more.\n\n"
                "Stay compliant. Book a demo!\n\nVera Novak\nPrivacy Solutions"
            ),
        },
        {
            "sender_role": "AE at infrastructure monitoring startup",
            "recipient_role": "SRE Manager",
            "industry": "Infrastructure / SRE",
            "high_subject": "Your StatusPage shows 4 P1 incidents this month (that's 2x your SLA)",
            "high_body": (
                "Hi Nate,\n\n"
                "Your public StatusPage shows 4 major incidents in the last 30 days, with "
                "average resolution time of 47 minutes. Your published SLA promises 99.95% — "
                "but 4 P1s at 47 min each is 188 minutes of downtime, which puts you at 99.87%. "
                "That's below your SLA and likely triggering credit obligations.\n\n"
                "We helped PagerDuty (yes, the monitoring company) reduce P1 MTTR from 52 to "
                "18 minutes by correlating alerts across their stack to surface root cause, not "
                "symptoms. Their P1 count dropped from 6/month to 1.5/month.\n\n"
                "I mapped your incident timeline against what our correlation engine would have "
                "surfaced. Worth reviewing together?\n\n— Harry"
            ),
            "low_subject": "Reduce Downtime with Intelligent Monitoring",
            "low_body": (
                "Hello,\n\nDowntime is expensive. Our monitoring platform uses AI to detect "
                "and resolve incidents faster than ever.\n\n"
                "Achieve 99.99% uptime. Schedule a demo!\n\nHarry Morgan\nSRE Solutions"
            ),
        },
        {
            "sender_role": "AE at contract lifecycle management startup",
            "recipient_role": "VP Legal Operations",
            "industry": "Legal Tech / CLM",
            "high_subject": "Your sales team is waiting 11 days for legal review (LinkedIn posts)",
            "high_body": (
                "Hi Pamela,\n\n"
                "Three of your sales reps posted on LinkedIn last month about 'slow legal reviews' "
                "costing them deals. One specifically mentioned an 11-day wait for a modified MSA. "
                "At your average deal size (~$120K ACV based on your pricing), even one lost deal "
                "per quarter from legal bottlenecks costs more than most CLM platforms.\n\n"
                "We automated first-pass contract review at DocuSign's legal team — MSA review "
                "time dropped from 9 days to 26 hours by auto-redlining standard terms against "
                "their approved playbook. Sales stopped complaining.\n\n"
                "I built a playbook coverage analysis for your standard terms (from your public "
                "T&Cs). 15 minutes to review?\n\n— Rachel"
            ),
            "low_subject": "Streamline Contract Management",
            "low_body": (
                "Hi,\n\nContract management is slowing your business down. Our CLM platform "
                "automates the entire contract lifecycle.\n\n"
                "Accelerate your deals. Let's connect!\n\nRachel Adams\nLegal Solutions"
            ),
        },
        {
            "sender_role": "AE at database optimization startup",
            "recipient_role": "Principal Database Engineer",
            "industry": "Data Infrastructure",
            "high_subject": "Your PostgreSQL queries are 6x slower than they should be (EXPLAIN plans)",
            "high_body": (
                "Hi Ivan,\n\n"
                "I noticed your public GraphQL endpoint at api.datavault.io returns query timing "
                "headers. Your 'getAccountHistory' query averages 2,340ms — for what's likely a "
                "B-tree index scan on a time-series table, that should be under 400ms. Classic "
                "signs of index bloat on a high-write PostgreSQL table.\n\n"
                "We optimized Instacart's PostgreSQL fleet and cut their p95 query latency from "
                "1,800ms to 290ms without schema changes — just intelligent index management "
                "and connection pooling that pgBouncer can't do.\n\n"
                "I have the timing data and a hypothesis about your specific bottleneck. "
                "20 minutes to dig in?\n\n— Ming"
            ),
            "low_subject": "Database Performance Optimization",
            "low_body": (
                "Hello,\n\nSlow database queries? Our optimization platform automatically "
                "tunes your databases for peak performance.\n\n"
                "Speed up your queries. Book a demo!\n\nMing Wu\nDatabase Solutions"
            ),
        },
        {
            "sender_role": "AE at workflow automation startup",
            "recipient_role": "COO",
            "industry": "Operations / BPM",
            "high_subject": "Your invoice approval takes 9 steps (I mapped your vendor portal)",
            "high_body": (
                "Hi Diane,\n\n"
                "I went through Crestline Group's vendor portal as a test supplier submission. "
                "Your invoice approval process has 9 manual steps across 3 systems (the portal, "
                "email for approvals, and what looks like NetSuite). Average time from submission "
                "to payment: 34 days. For context, companies using automated AP workflows average "
                "11 days (Ardent Partners 2024 benchmark).\n\n"
                "We automated Compass Group's AP workflow — 9 steps became 3, processing time "
                "dropped from 28 to 7 days, and they captured $1.1M in early payment discounts "
                "they'd been missing.\n\n"
                "I documented your current flow with improvement recommendations. Want it?\n\n— James"
            ),
            "low_subject": "Automate Your Business Workflows",
            "low_body": (
                "Hello,\n\nManual workflows are holding your business back. Our automation "
                "platform streamlines operations and eliminates bottlenecks.\n\n"
                "Work smarter. Schedule a demo!\n\nJames Park\nAutomation Solutions"
            ),
        },
        {
            "sender_role": "AE at video analytics startup",
            "recipient_role": "Head of Physical Security",
            "industry": "Security / IoT",
            "high_subject": "Your 240 cameras are generating alerts your team ignores (SOC data)",
            "high_body": (
                "Hi Patrick,\n\n"
                "Metro Retail's security RFP from last year (publicly posted) mentions 240 "
                "cameras across 18 locations with 'excessive false alarm rates.' At that camera "
                "count with standard motion detection, you're probably generating 3,000+ alerts "
                "per day — which means your SOC team has alert fatigue and responds to maybe "
                "5% of triggers.\n\n"
                "We deployed intelligent video analytics at Brookfield Properties (similar scale) "
                "and reduced actionable alerts from 2,800/day to 45/day while catching 94% of "
                "real incidents. The key: behavioral detection vs. motion detection.\n\n"
                "I modeled alert volumes for your camera count and location types. 15 minutes?\n\n— Kelly"
            ),
            "low_subject": "Smart Video Analytics for Security",
            "low_body": (
                "Hello,\n\nTraditional security cameras generate too many false alarms. "
                "Our AI video analytics platform delivers real-time, accurate threat detection.\n\n"
                "Upgrade your security. Book a demo!\n\nKelly Martinez\nSecurity Solutions"
            ),
        },
        {
            "sender_role": "AE at customer feedback platform",
            "recipient_role": "VP Customer Experience",
            "industry": "CX / Voice of Customer",
            "high_subject": "Your NPS survey response rate is ~12% (leaving 88% unheard)",
            "high_body": (
                "Hi Christine,\n\n"
                "Based on Apex SaaS's G2 page mentioning 'quarterly NPS surveys' and your "
                "customer count (~3,200 from your case studies), you're probably hearing from "
                "about 384 customers per quarter. That 12% response rate means decisions about "
                "product, support, and renewals are based on the most passionate voices — not "
                "a representative sample.\n\n"
                "We added passive signal analysis (support tickets, product usage, social "
                "mentions) to Typeform's VoC program and gave them sentiment data on 91% of "
                "customers — not just the 14% who answered surveys. Churn prediction accuracy "
                "went from 61% to 84%.\n\n"
                "I have a gap analysis between your survey data and available passive signals. "
                "Worth 15 minutes?\n\n— Eve"
            ),
            "low_subject": "Better Customer Feedback",
            "low_body": (
                "Hi,\n\nListening to customers is the key to growth. Our platform captures "
                "and analyzes feedback across every channel.\n\n"
                "Hear the voice of your customer. Let's talk!\n\nEve Lawson\nCX Solutions"
            ),
        },
        {
            "sender_role": "AE at localization platform",
            "recipient_role": "VP International",
            "industry": "Localization / i18n",
            "high_subject": "Your German site has 14 untranslated strings (I checked)",
            "high_body": (
                "Hi Stefan,\n\n"
                "I browsed FlowApp's German-language site and found 14 UI strings still in "
                "English — mostly in your settings page and error messages. Your Japanese site "
                "has 23. These aren't edge cases: the settings page gets hit by every user.\n\n"
                "For context, incomplete localization reduces conversion by 13% per market "
                "(CSA Research 2024). At your estimated German revenue (~$4M/yr from your "
                "'available in 8 languages' marketing), that's $520K in friction.\n\n"
                "We automated continuous localization for Canva across 100+ languages — new "
                "strings get translated and deployed within 2 hours of code merge, zero manual "
                "handoff.\n\n"
                "I have the full string audit for your top 5 markets. Want it?\n\n— Ana"
            ),
            "low_subject": "AI-Powered Localization Platform",
            "low_body": (
                "Hi,\n\nGoing global? Our localization platform uses AI to translate your "
                "product into 100+ languages faster and cheaper.\n\n"
                "Expand internationally. Book a demo!\n\nAna Perez\nLocalization Solutions"
            ),
        },
        {
            "sender_role": "AE at accessibility testing platform",
            "recipient_role": "VP Digital Experience",
            "industry": "Accessibility / Compliance",
            "high_subject": "Your site has 47 WCAG AA violations (automated scan)",
            "high_body": (
                "Hi Linda,\n\n"
                "I ran Beacon Corp's public website through a WCAG 2.1 AA scan. 47 violations, "
                "including 8 critical: missing alt text on product images, form inputs without "
                "labels, and insufficient color contrast on your CTA buttons. Beyond compliance "
                "risk (DOJ settlements averaged $1.2M in 2024), these issues affect 26% of your "
                "user base who use assistive technologies.\n\n"
                "We remediated similar issues for Target.com in 6 weeks and now continuously "
                "scan their 30,000+ pages. They haven't had an accessibility complaint in "
                "2 years.\n\n"
                "I have the full scan report with prioritized remediation steps. Free to send — "
                "no pitch required. If you want to discuss next steps, I'm here.\n\n— Chris"
            ),
            "low_subject": "Web Accessibility Compliance",
            "low_body": (
                "Hello,\n\nAccessibility isn't optional — it's the law. Our platform helps "
                "you achieve and maintain WCAG compliance.\n\n"
                "Avoid lawsuits. Schedule a demo!\n\nChris Donovan\nAccessibility Solutions"
            ),
        },
        {
            "sender_role": "AE at meeting intelligence platform",
            "recipient_role": "VP Engineering",
            "industry": "Productivity / Collaboration",
            "high_subject": "Your engineers are in 31 hours of meetings per week (calendar analysis)",
            "high_body": (
                "Hi Raj,\n\n"
                "I looked at public calendar data for 8 of your engineers (Google Calendar sharing "
                "set to 'free/busy' — visible to anyone with the link). Average: 31 hours of "
                "meetings per week, with 40% being recurring syncs with no agenda. Shopify's "
                "engineering team published data showing that cutting meetings from 32 to 18 hours "
                "increased code output by 42%.\n\n"
                "We analyzed and restructured meeting culture at Atlassian's platform team. "
                "They went from 29 to 14 hours/week of meetings and shipped their next milestone "
                "3 weeks early. The key was making the cost of each meeting visible to organizers.\n\n"
                "I have the anonymized calendar analysis for your team. Worth a 15-min review?\n\n— Grace"
            ),
            "low_subject": "Reduce Meeting Overload",
            "low_body": (
                "Hi,\n\nToo many meetings killing productivity? Our platform uses AI to "
                "optimize your team's meeting culture.\n\n"
                "Get hours back. Let's connect!\n\nGrace Liu\nProductivity Solutions"
            ),
        },
        {
            "sender_role": "AE at incident management platform",
            "recipient_role": "Director of Engineering",
            "industry": "DevOps / Incident Management",
            "high_subject": "Your MTTR is 47 mins but your TTD is 23 of those (detection gap)",
            "high_body": (
                "Hi Taylor,\n\n"
                "Based on your StatusPage data over the last 6 months, your average MTTR is "
                "47 minutes. But looking at the timestamps, ~23 minutes is time-to-detect — "
                "meaning your team spends half the incident just finding out there's a problem. "
                "That's a detection gap, not a resolution gap.\n\n"
                "We cut TTD from 19 to 2.5 minutes at Datadog (yes, the monitoring company uses "
                "a separate incident tool) by correlating customer-facing signals with infra "
                "metrics. Their total MTTR dropped from 41 to 14 minutes.\n\n"
                "I charted your detection vs. resolution time split for each incident. "
                "15 minutes to review?\n\n— Marcus"
            ),
            "low_subject": "Modern Incident Management",
            "low_body": (
                "Hello,\n\nIncidents happen — it's how you respond that matters. Our platform "
                "automates incident detection, response, and post-mortems.\n\n"
                "Reduce MTTR. Book a demo!\n\nMarcus Bell\nIncident Solutions"
            ),
        },
        {
            "sender_role": "AE at account-based marketing platform",
            "recipient_role": "VP Demand Generation",
            "industry": "B2B Marketing / ABM",
            "high_subject": "73% of your target accounts aren't seeing your ads (6sense gap)",
            "high_body": (
                "Hi Natalie,\n\n"
                "I ran Apex Corp's ABM program through our competitive intelligence tool. "
                "Based on your LinkedIn Ads transparency page and the 200 target accounts "
                "listed on your 'Our Customers' page, only about 54 of those accounts have "
                "active ad impressions from you. That's a 73% coverage gap in your ICP.\n\n"
                "We closed the same gap for Snowflake's enterprise ABM program: their "
                "coverage went from 31% to 89% by adding display, CTV, and direct mail "
                "orchestration to their LinkedIn-only approach. Pipeline from target accounts "
                "grew 3.4x in two quarters.\n\n"
                "I mapped your current coverage against your target account list. "
                "20 minutes to review?\n\n— Philip"
            ),
            "low_subject": "Account-Based Marketing Platform",
            "low_body": (
                "Hi,\n\nReady to level up your ABM strategy? Our platform helps you target, "
                "engage, and convert high-value accounts.\n\n"
                "Drive pipeline growth. Schedule a demo!\n\nPhilip Hayes\nABM Solutions"
            ),
        },
        {
            "sender_role": "AE at QA automation platform",
            "recipient_role": "QA Director",
            "industry": "Software Quality / Testing",
            "high_subject": "Your test suite takes 4.5 hours (your CI logs are public)",
            "high_body": (
                "Hi Frank,\n\n"
                "Your public CI dashboard shows NovaSoft's main test suite runs for 4.5 hours — "
                "with 30% of that time spent on flaky tests that are retried 2-3 times. At your "
                "deployment frequency (~8 deploys/day from your GitHub activity), that means your "
                "team waits a total of 36 engineer-hours per day for CI. At $85/hr fully loaded, "
                "that's $3,060/day or $780K/year in wait time.\n\n"
                "We analyzed and fixed Spotify's test suite: quarantined the 40 flakiest tests, "
                "parallelized the rest, and cut total run time from 5.2 hours to 38 minutes. "
                "Their deploy frequency went from 6/day to 24/day.\n\n"
                "I identified the 15 flakiest tests in your public test results. Review together?\n\n— Deepa"
            ),
            "low_subject": "Faster Test Automation",
            "low_body": (
                "Hello,\n\nSlow tests slowing you down? Our QA automation platform "
                "makes testing faster and more reliable.\n\n"
                "Ship faster with confidence. Book a demo!\n\nDeepa Sharma\nQA Solutions"
            ),
        },
        {
            "sender_role": "AE at onboarding platform",
            "recipient_role": "Head of Growth",
            "industry": "SaaS / Product-Led Growth",
            "high_subject": "67% of your trial signups never complete onboarding (product data)",
            "high_body": (
                "Hi Jamie,\n\n"
                "I signed up for VaultDB's free trial and tracked the experience. Your "
                "onboarding has 7 steps, requires a credit card on step 2, and the 'aha moment' "
                "(first successful query) doesn't happen until step 6. By Tolstoy's PLG benchmark "
                "data, you're losing 67% of signups before they see value — most at the credit "
                "card gate.\n\n"
                "We re-sequenced Airtable's onboarding to put the 'aha moment' at step 2 "
                "(create your first base with sample data) and moved credit card to step 5. "
                "Trial-to-paid conversion increased 34% in 8 weeks.\n\n"
                "I recorded a Loom of the current experience with timestamps on each drop-off "
                "point. Want to see it?\n\n— Sasha"
            ),
            "low_subject": "Improve Your User Onboarding",
            "low_body": (
                "Hi,\n\nUser onboarding is where growth happens. Our platform helps you "
                "create personalized onboarding experiences that convert.\n\n"
                "Boost trial conversions. Let's talk!\n\nSasha Kim\nGrowth Solutions"
            ),
        },
    ]


def save_dataset(filepath: str = "results/synthetic_dataset.json") -> None:
    """Save the full dataset to JSON."""
    emails = generate_dataset()
    data = {
        "metadata": {
            "name": "LLM Calibration Study — Synthetic B2B Email Dataset",
            "version": "1.0",
            "n_scenarios": 50,
            "n_emails": len(emails),
            "design": "Paired (high/low quality per scenario)",
            "ground_truth_source": "By construction — not human-labeled",
            "purpose": "Calibration test set for measuring LLM confidence alignment",
        },
        "emails": [e.to_dict() for e in emails],
    }
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(emails)} emails to {filepath}")


if __name__ == "__main__":
    save_dataset()
    # Print summary
    emails = generate_dataset()
    industries = set(e.industry for e in emails)
    print(f"\nDataset summary:")
    print(f"  Total emails: {len(emails)}")
    print(f"  High quality: {sum(1 for e in emails if e.quality == 'high')}")
    print(f"  Low quality: {sum(1 for e in emails if e.quality == 'low')}")
    print(f"  Industries: {len(industries)}")
    for ind in sorted(industries):
        print(f"    - {ind}")
