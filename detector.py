"""ScamLens: evidence-based email scam checker.
Link ka hona, email ki length ya sirf 'OTP' word kabhi score nahi badhata."""
import re, ipaddress
from urllib.parse import urlparse

URL_RE = re.compile(r'(?:https?://|www\.)[^\s<>"\')\]]+', re.I)
MD_RE = re.compile(r'\[([^\]]+)\]\(((?:https?://)[^)\s]+)\)', re.I)

# Kisi se secret maangna
SECRET = r'(otp|one[- ]time (password|code)|password|\bpin\b|cvv|card (number|details)|bank (account )?details|verification code)'
ASK = r'\b(share|send|reply with|provide|enter|submit|confirm|verify|update|tell|give|forward)\b'
SECRET_ASK = re.compile(ASK + r'[^.!?\n]{0,50}?\b' + SECRET, re.I)
# "Never share your OTP" jaisi warning
NEGATION = re.compile(r"\b(never|do not|don't|dont|will not|won't|not to|no one|nobody)\b", re.I)

MONEY_ASK = re.compile(r'\b(pay|send|transfer|deposit)\b[^.!?\n]{0,60}?(\bfee\b|\bcharges?\b|gift ?cards?|bitcoin|crypto|\bupi\b)|\b(registration|processing|security|joining|release|clearance) (fee|charge|deposit)\b', re.I)
PRIZE = re.compile(r"\b(you(\s+have|'ve)? won|lottery|jackpot|claim your (prize|reward|refund|gift)|selected as (a |the )?winner|guaranteed (returns?|income))\b", re.I)
THREAT = re.compile(r'\b(urgent(ly)?|immediately|within \d+ ?(hours?|hrs?|minutes?)|(account|card|kyc|service)[^.!?\n]{0,40}(blocked|suspended|closed|deactivated|expire[sd]?)|legal action|final warning)\b', re.I)

SHORTENERS = {'bit.ly','tinyurl.com','t.co','is.gd','cutt.ly','rb.gy','ow.ly','shorturl.at'}
BRANDS = {'paypal':['paypal.com'], 'amazon':['amazon.com','amazon.in'], 'google':['google.com','google.co.in'],
          'microsoft':['microsoft.com'], 'flipkart':['flipkart.com'], 'paytm':['paytm.com'],
          'netflix':['netflix.com'], 'hdfcbank':['hdfcbank.com','hdfcbank.net','hdfc.bank.in']}

def _host(url):
    if not url.lower().startswith('http'):
        url = 'http://' + url
    try:
        return (urlparse(url).hostname or '').lower().rstrip('.')
    except ValueError:
        return ''

def _same_site(host, domain):
    return host == domain or host.endswith('.' + domain)

def check_link(url):
    """Return (strong_reasons, weak_reasons)."""
    strong, weak = [], []
    host = _host(url)
    if not host:
        return strong, ['Link padha nahi ja saka']
    try:
        ipaddress.ip_address(host)
        strong.append('Link mein domain ki jagah IP address hai')
    except ValueError:
        pass
    netloc = re.sub(r'^https?://', '', url, flags=re.I).split('/')[0].split('?')[0]
    if '@' in netloc:
        strong.append("Link mein '@' se asli website chhupayi gayi hai")
    if 'xn--' in host or not host.isascii():
        weak.append('Domain mein special (look-alike ho sakne wale) characters hain')
    if host in SHORTENERS:
        weak.append('Short link hai, asli website dikhti nahi')
    plain = host.translate(str.maketrans('013', 'ole'))
    for brand, real in BRANDS.items():
        if brand in re.split(r'[.-]', plain) and not any(_same_site(host, d) for d in real):
            strong.append(f"Domain mein '{brand}' hai par yeh humari official list mein nahi hai")
    return strong, weak

def _sentences(text):
    return [s for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]

def analyze(text):
    if not text or not text.strip():
        raise ValueError('Email text khali hai')
    strong, weak, links = [], [], []

    # Link ka dikhaya naam aur asli address alag?
    for shown, real in MD_RE.findall(text):
        m = re.search(r'(?:https?://|www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)', shown, re.I)
        if m:
            a, b = _host(m.group(1)).removeprefix('www.'), _host(real).removeprefix('www.')
            if not (_same_site(a, b) or _same_site(b, a)):
                strong.append(f'Link dikhata hai {a} par kholta hai {b}')

    urls = [u.rstrip('.,;:!?') for u in URL_RE.findall(text)]
    for u in dict.fromkeys(urls):
        s, w = check_link(u)
        strong += s; weak += w
        links.append({'link': u, 'issues': ', '.join(s + w) or 'Koi jaana-pehchana warning sign nahi (safe hone ki guarantee nahi)'})

    strong_link = bool(strong)
    body = URL_RE.sub(' ', text)
    asks_secret = asks_money = prize = threat = False
    for sent in _sentences(body):
        for clause in re.split(r'\b(?:but|however)\b|[;,]', sent, flags=re.I):
            m = SECRET_ASK.search(clause)
            # Asli login mail bhi kehta hai "OTP enter karo"; bad link ke bina ise request mat maano
            normal_login = bool(m) and not strong_link and m.group(1).lower() in ('enter', 'verify', 'confirm', 'submit') \
                and re.fullmatch(r'otp|one[- ]time (password|code)|verification code', m.group(2), re.I)
            if m and not normal_login and not NEGATION.search(clause[:m.end()]):
                asks_secret = True
            m = MONEY_ASK.search(clause)
            if m and not (NEGATION.search(clause) or re.search(r'\bno (registration|processing|security|joining)', clause, re.I)):
                asks_money = True
        prize = prize or bool(PRIZE.search(sent))
        threat = threat or bool(THREAT.search(sent))

    reasons = []
    if asks_secret: reasons.append('OTP, password ya bank/card detail maangi ja rahi hai')
    if asks_money: reasons.append('Fee, deposit ya payment maangi ja rahi hai')
    if prize: reasons.append('Inaam ya guaranteed kamai ka laalach hai')
    if threat: reasons.append('Jaldbaazi ya dhamki wali language hai')
    reasons += list(dict.fromkeys(strong + weak))

    request = asks_secret or asks_money
    bad_link = bool(strong)
    if (request and (threat or prize or bad_link)) or (bad_link and (threat or prize)):
        verdict = 'Likely Scam'
    elif request or bad_link or prize or (threat and weak):
        verdict = 'Suspicious - verify karo'
    else:
        verdict = 'No strong scam signs'
    return {'verdict': verdict, 'reasons': reasons, 'links': links}
