"""Run sample questions. Read each answer against the PDFs and mark it yourself."""
import time
from dotenv import load_dotenv
import rag

QUESTIONS = [
    "What are the personal loan foreclosure charges?",
    "Can I part-prepay my personal loan?",
    "What happens if a UPI payment fails but money is debited?",
    "What is the UPI mandate fee?",
    "What is the FD interest rate for exactly 3 years?",
    "What is the minimum balance for a savings account?",
    "What documents are needed for KYC?",
    "What are the credit card late payment charges?",
    "Does FinBase offer cryptocurrency trading?",
    "Can I get a 30-year home loan?",
]
load_dotenv()
index = rag.Index()
for q in QUESTIONS:
    r = rag.answer(index, q, [])
    print(f"\nQ: {q}\nA: {r['answer']}\nSources: {[(s['file'], s['page']) for s in r['sources']]}")
    time.sleep(13)  # stay within free-tier rate limits
