import google.generativeai as genai
from database import lookup_customer

def setup_gemini(api_key):
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.0-flash")

def process_ticket(model, customer_id, message):
    customer = lookup_customer(customer_id)

    if customer:
        customer_info = f"""
Customer ID: {customer['customer_id']}
Name: {customer['name']}
Email: {customer['email']}
Plan: {customer['plan']}
"""
    else:
        customer_info = "Customer not found."

    prompt = f"""
You are a customer support triage agent.

Customer Information:
{customer_info}

Customer Message:
{message}

Tasks:
1. Classify the ticket (Refund, Billing, Technical, General).
2. Determine urgency (Low, Medium, High).
3. Generate a professional customer reply.
4. Decide if escalation to a human is needed.

Return the result in a clear format.
"""

    response = model.generate_content(prompt)
    return response.text