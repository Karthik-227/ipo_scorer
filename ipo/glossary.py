"""One plain sentence per scoring factor: what it is, and which direction is good. Keyed "category.factor"."""

EXPLAIN = {
    # Business & your view
    "business.industry": "How promising you think the company's industry is. This is your own 1-10 score; higher is better.",
    "business.moat": "How hard it is for rivals to copy this company, for example a strong brand. Your own 1-10 score; higher is better.",
    "business.mgmt": "How honest and capable the owners and managers seem. Your own 1-10 score; higher is better.",
    "business.sentiment": "How much investors currently like this sector. Popular sectors tend to list at higher prices.",
    "business.gut": "Your overall feeling about this company, from 1 to 10.",
    # Financial health
    "financials.rev": "How fast the company's sales grow each year. Faster is better.",
    "financials.pat": "How fast the company's profit grows each year. Faster is better.",
    "financials.ebitda": "Profit left from every 100 rupees of sales, before interest and tax. Higher means a more profitable business.",
    "financials.roce": "Profit earned for every 100 rupees the business uses. Higher means the money is being used well.",
    "financials.de": "How much the company has borrowed compared to its own money. Less debt is safer.",
    "financials.icr": "How easily the company can pay its loan interest from its profit. Higher is safer.",
    "financials.cash": "How much of the profit turns into real cash. Around 1 or more is healthy; below 0 is a warning.",
    "financials.conc": "How much of the sales come from just 5 customers. Lower is safer, because losing one hurts less.",
    # Valuation
    "valuation.pe": "How many years of profit you pay for the share, compared with similar listed companies. Cheaper than them is better.",
    "valuation.peg": "The price compared with how fast profit is growing. A low number means you pay little for the growth.",
    "valuation.evs": "The company's value compared with its sales, against similar companies. Lower than them is better.",
    # Offer structure
    "offer.ofs": "OFS means existing owners sell their shares, so the money goes to them, not the company. More fresh money for the company is better.",
    "offer.psell": "How much of their own shares the founders are selling. Selling a lot can mean they are cashing out.",
    "offer.phold": "How much of the company the founders still own after the IPO. Higher means they stay committed.",
    "offer.weak": "How much of the new money goes to repaying debt or vague 'general purposes' instead of growth. Less is better.",
    "offer.stepup": "How much higher the IPO price is than what early investors paid recently. A big jump means they cash out at a large profit.",
    "offer.pevc": "How much of the shares on sale belong to private investment funds that are leaving. More exit means less confidence.",
    # Promoters & governance
    "governance.record": "Whether the founders have criminal cases or regulator (SEBI) action against them, or the auditor doubted the accounts. A clean record is best.",
    "governance.lit": "The size of court cases against the company compared with what it is worth. Smaller is safer.",
    "governance.rpt": "Business done with companies linked to the founders' family or friends. Less is safer.",
    "governance.pledge": "Founders' shares that are kept as security for loans. Less is safer.",
    "governance.audch": "How often the company changed its auditor. Frequent changes can hide problems.",
    "governance.exits": "Top managers who left in the last year. Fewer is better.",
    "governance.news": "Bad news found about the company or its owners, such as fraud or raids. 0 means nothing bad was found.",
    # Demand
    "demand.anchor": "Big institutions that buy shares just before the IPO opens. More well-known names means more trust.",
    "demand.qib": "How many times big institutions asked for more shares than were offered. Higher means stronger demand; most bids come on the last day.",
    "demand.nii": "How many times wealthy individual investors asked for more shares than were offered. Higher means more demand.",
    "demand.retail": "How many times small investors asked for more shares than were offered. Higher means more demand.",
    # Market mood
    "market.nifty": "How the overall stock market moved in the last 30 days. A rising market helps new listings.",
    "market.vix": "The market's fear meter. Low means calm; high means nervous, which hurts listings.",
    "market.recent": "How much other recent IPOs gained on listing day. Good recent listings usually lift new ones.",
    # Grey market
    "gmp.gmp": "The unofficial price people pay for IPO shares before listing, as a % above the issue price. A premium hints at a gain, but it is unofficial and often wrong.",
    # Buzz
    "buzz.sent": "Whether news headlines and broker reviews about this IPO are mostly positive or negative.",
    "buzz.vol": "How much the IPO is being talked about. A lot of talk can mean real interest, but also just hype.",
    # Supply
    "supply.lock": "Shares that early investors can sell soon after listing. More shares freeing up means more selling pressure.",
    "supply.size": "The total money being raised. A small issue is easier to oversubscribe; a very large one needs a lot of demand.",
}


def explain(category: str, factor: str) -> str:
    return EXPLAIN.get(f"{category}.{factor}", "")
