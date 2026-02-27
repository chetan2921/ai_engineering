import os
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel, Field
from typing import List, Optional

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ============================================
# PYDANTIC MODELS
# These define exactly what you want back.
# The LLM must match this structure.
# Nested models = nested JSON
# ============================================

class Experience(BaseModel):
    company: str = Field(description="Company name")
    role: str = Field(description="Job title")
    duration: str = Field(description="Duration e.g. Jan 2022 - Mar 2024")
    years: float = Field(description="Total years in this role as a number")
    responsibilities: List[str] = Field(description="Key responsibilities, max 4 points")
    technologies: List[str] = Field(description="Technologies used in this role")


class Education(BaseModel):
    institution: str = Field(description="University or institution name")
    degree: str = Field(description="Degree type e.g. B.Tech, MBA")
    field: str = Field(description="Field of study")
    year: Optional[str] = Field(description="Graduation year or null")
    gpa: Optional[str] = Field(description="GPA if mentioned or null")


class Project(BaseModel):
    name: str = Field(description="Project name")
    description: str = Field(description="One line description")
    technologies: List[str] = Field(description="Technologies used")
    impact: Optional[str] = Field(description="Measurable impact or result if mentioned")


class Resume(BaseModel):
    # Personal Info
    full_name: str = Field(description="Candidate full name")
    email: Optional[str] = Field(description="Email address or null")
    phone: Optional[str] = Field(description="Phone number or null")
    location: Optional[str] = Field(description="City, Country or null")
    linkedin: Optional[str] = Field(description="LinkedIn URL or null")
    github: Optional[str] = Field(description="GitHub URL or null")

    # Summary
    professional_summary: str = Field(description="2-3 sentence professional summary, generate one if not present")
    career_level: str = Field(description="Junior/Mid/Senior/Lead/Principal based on experience")

    # Skills
    technical_skills: List[str] = Field(description="All technical skills mentioned")
    soft_skills: List[str] = Field(description="Soft skills if mentioned")
    languages: List[str] = Field(description="Programming languages only")
    frameworks: List[str] = Field(description="Frameworks and libraries")
    tools: List[str] = Field(description="Tools, platforms, cloud services")

    # Experience
    total_experience_years: float = Field(description="Total years of work experience")
    experiences: List[Experience] = Field(description="Work experience entries")

    # Education
    education: List[Education] = Field(description="Education entries")

    # Projects
    projects: List[Project] = Field(description="Notable projects")

    # AI Analysis
    top_strengths: List[str] = Field(description="Top 3 candidate strengths based on resume")
    skill_gaps: List[str] = Field(description="Potential skill gaps or areas to improve")
    best_fit_roles: List[str] = Field(description="5 job titles this candidate is best suited for")
    ats_score: int = Field(description="ATS friendliness score 1-100 based on formatting and keywords")


# ============================================
# SAMPLE RESUME TEXT
# Use this if you don't have a PDF handy
# ============================================

SAMPLE_RESUME = """
Chetan Jain
Flutter Developer | Mobile Engineer
chetan@email.com | +91 98765 43210 | Bangalore, India
github.com/chetanjain | linkedin.com/in/chetanjain

EXPERIENCE

Senior Flutter Developer — AppStudio India
Jan 2022 – Present (2.5 years)
- Built 8 production Flutter apps with 500K+ total downloads on Play Store and App Store
- Implemented complex state management using Riverpod and BLoC pattern
- Integrated REST APIs, Firebase, and payment gateways (Razorpay, Stripe)
- Mentored 3 junior developers and led code reviews
- Reduced app crash rate by 40% through systematic debugging and testing
Technologies: Flutter, Dart, Firebase, REST APIs, Riverpod, BLoC, Git

Flutter Developer — FreelanceProjects.com
Jun 2020 – Dec 2021 (1.5 years)  
- Delivered 12 freelance Flutter projects for clients across US, UK, and India
- Built e-commerce, fintech, and social networking apps
- Worked directly with clients to gather requirements and deliver on time
Technologies: Flutter, Dart, Firebase, SQLite, Provider

EDUCATION
B.Tech in Computer Science — VIT University, 2020
GPA: 8.2/10

PROJECTS
AI-Powered Expense Tracker
Built a Flutter app with AI categorization of expenses using ML Kit
Technologies: Flutter, ML Kit, Firebase, Dart
Result: 4.8 star rating, 10K downloads

Real-time Chat App
WhatsApp-style chat app with end-to-end encryption
Technologies: Flutter, Firebase, WebSockets
Impact: Used by 2000+ daily active users

SKILLS
Languages: Dart, Python (basics), JavaScript (basics)
Frameworks: Flutter, Firebase, REST APIs
Tools: Git, VS Code, Android Studio, Figma, Postman
Soft Skills: Team leadership, client communication, problem solving
"""


# ============================================
# CORE PARSER FUNCTIONS
# ============================================

def parse_resume_text(resume_text: str) -> dict:
    parser = JsonOutputParser(pydantic_object=Resume)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert HR analyst and resume parser.
        Extract ALL information from the resume accurately.
        For fields not found, use null for optional fields.
        Generate professional summaries where missing.
        Be accurate with years of experience calculations.
        
        Return ONLY valid JSON matching this format:
        {format_instructions}"""),
        ("user", "Parse this resume completely:\n\n{resume}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    return chain.invoke({"resume": resume_text})


def parse_resume_pdf(pdf_path: str) -> dict:
    print(f"📄 Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    full_text = "\n".join([page.page_content for page in pages])
    print(f"✅ Extracted {len(full_text)} characters from PDF\n")
    return parse_resume_text(full_text)


# ============================================
# JOB MATCHER
# Takes a parsed resume + job description
# Returns match score and analysis
# This is genuinely useful and impressive
# ============================================

class JobMatch(BaseModel):
    match_score: int = Field(description="Overall match percentage 0-100")
    matching_skills: List[str] = Field(description="Skills candidate has that job requires")
    missing_skills: List[str] = Field(description="Skills job requires that candidate lacks")
    experience_fit: str = Field(description="Over/Under/Perfect fit for experience requirement")
    strong_points: List[str] = Field(description="Why this candidate is strong for this role")
    concerns: List[str] = Field(description="Potential concerns or red flags")
    recommendation: str = Field(description="Hire/Maybe/Pass with one sentence reason")
    interview_questions: List[str] = Field(description="5 targeted interview questions based on resume gaps")


def match_resume_to_job(resume_data: dict, job_description: str) -> dict:
    parser = JsonOutputParser(pydantic_object=JobMatch)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a senior technical recruiter with 10 years experience.
        Analyze the candidate's resume against the job description.
        Be honest and objective — not every candidate is a good fit.
        
        Return ONLY valid JSON:
        {format_instructions}"""),
        ("user", """Resume Summary:
Name: {name}
Career Level: {level}
Total Experience: {exp} years
Technical Skills: {skills}
Best Fit Roles: {roles}

Job Description:
{job_desc}""")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser

    return chain.invoke({
        "name": resume_data.get("full_name", "Candidate"),
        "level": resume_data.get("career_level", "Unknown"),
        "exp": resume_data.get("total_experience_years", 0),
        "skills": ", ".join(resume_data.get("technical_skills", [])),
        "roles": ", ".join(resume_data.get("best_fit_roles", [])),
        "job_desc": job_description
    })


# ============================================
# DISPLAY FUNCTIONS
# Clean terminal output for parsed data
# ============================================

def display_resume(data: dict):
    print("\n" + "="*60)
    print("   PARSED RESUME")
    print("="*60)

    print(f"\n👤 {data.get('full_name')}")
    print(f"   Level: {data.get('career_level')} | Experience: {data.get('total_experience_years')} years")
    print(f"   Email: {data.get('email')} | Location: {data.get('location')}")

    print(f"\n📝 Summary:")
    print(f"   {data.get('professional_summary')}")

    print(f"\n💻 Languages: {', '.join(data.get('languages', []))}")
    print(f"🔧 Frameworks: {', '.join(data.get('frameworks', []))}")
    print(f"🛠  Tools: {', '.join(data.get('tools', []))}")

    print(f"\n💼 Experience:")
    for exp in data.get("experiences", []):
        print(f"   • {exp.get('role')} at {exp.get('company')} ({exp.get('duration')})")

    print(f"\n🎓 Education:")
    for edu in data.get("education", []):
        print(f"   • {edu.get('degree')} in {edu.get('field')} — {edu.get('institution')}")

    print(f"\n🚀 Projects:")
    for proj in data.get("projects", []):
        print(f"   • {proj.get('name')}: {proj.get('description')}")

    print(f"\n⭐ Top Strengths:")
    for s in data.get("top_strengths", []):
        print(f"   • {s}")

    print(f"\n📈 Best Fit Roles:")
    for r in data.get("best_fit_roles", []):
        print(f"   • {r}")

    print(f"\n🎯 ATS Score: {data.get('ats_score')}/100")


def display_job_match(match: dict, candidate_name: str):
    score = match.get("match_score", 0)
    emoji = "🟢" if score >= 70 else "🟡" if score >= 50 else "🔴"

    print(f"\n{emoji} Match Score: {score}/100")
    print(f"   Experience Fit: {match.get('experience_fit')}")
    print(f"   Recommendation: {match.get('recommendation')}")

    print(f"\n✅ Matching Skills:")
    for s in match.get("matching_skills", []):
        print(f"   • {s}")

    print(f"\n❌ Missing Skills:")
    for s in match.get("missing_skills", []):
        print(f"   • {s}")

    print(f"\n💪 Strong Points:")
    for s in match.get("strong_points", []):
        print(f"   • {s}")

    print(f"\n⚠️  Concerns:")
    for c in match.get("concerns", []):
        print(f"   • {c}")

    print(f"\n❓ Interview Questions to Ask:")
    for i, q in enumerate(match.get("interview_questions", []), 1):
        print(f"   {i}. {q}")


# ============================================
# Sample Job Descriptions to test matching
# ============================================

SAMPLE_JOBS = {
    "1": {
        "title": "AI Engineer",
        "description": """
        We are looking for an AI Engineer to join our team.
        Requirements:
        - 2+ years Python experience
        - Experience with LLMs (OpenAI, Anthropic, or open source)
        - Knowledge of LangChain or similar frameworks
        - REST API development with FastAPI
        - Basic understanding of vector databases
        - Experience deploying ML models to production
        - Nice to have: Mobile development experience, Flutter
        """
    },
    "2": {
        "title": "Senior Flutter Developer",
        "description": """
        Senior Flutter Developer needed for fintech startup.
        Requirements:
        - 3+ years Flutter/Dart experience
        - Strong state management (BLoC, Riverpod)
        - Payment gateway integrations
        - Firebase expertise
        - App Store / Play Store deployment
        - Team leadership experience
        - CI/CD pipelines
        """
    },
    "3": {
        "title": "Full Stack Developer",
        "description": """
        Full Stack Developer for SaaS product.
        Requirements:
        - React or Flutter for frontend
        - Node.js or Python backend
        - REST API design
        - PostgreSQL or MongoDB
        - Docker and cloud deployment (AWS/GCP)
        - 3+ years experience
        """
    }
}


# ============================================
# Main App
# ============================================

def main():
    print("=" * 60)
    print("   RESUME PARSER + JOB MATCHER")
    print("=" * 60)
    print("\n  1. Parse sample resume")
    print("  2. Parse your own resume (paste text)")
    print("  3. Parse PDF resume")
    print("  4. Parse + match to a job")
    print("  5. Full pipeline (parse + match all 3 jobs)")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        print("\n⏳ Parsing sample resume...")
        data = parse_resume_text(SAMPLE_RESUME)
        display_resume(data)

        save = input("\n💾 Save full JSON? (y/n): ").strip()
        if save == "y":
            with open("parsed_resume.json", "w") as f:
                json.dump(data, f, indent=2)
            print("Saved to parsed_resume.json")

    elif choice == "2":
        print("\nPaste your resume text (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        resume_text = "\n".join(lines)
        print("\n⏳ Parsing...")
        data = parse_resume_text(resume_text)
        display_resume(data)

    elif choice == "3":
        pdf_path = input("\nEnter PDF file path: ").strip()
        if not Path(pdf_path).exists():
            print("❌ File not found")
            return
        data = parse_resume_pdf(pdf_path)
        display_resume(data)

    elif choice == "4":
        print("\n⏳ Parsing resume first...")
        data = parse_resume_text(SAMPLE_RESUME)
        display_resume(data)

        print("\n\nPick a job to match against:")
        for key, job in SAMPLE_JOBS.items():
            print(f"  {key}. {job['title']}")
        job_choice = input("\nChoice: ").strip()

        if job_choice in SAMPLE_JOBS:
            job = SAMPLE_JOBS[job_choice]
            print(f"\n⏳ Matching against: {job['title']}...")
            match = match_resume_to_job(data, job["description"])
            display_job_match(match, data.get("full_name", "Candidate"))

    elif choice == "5":
        print("\n⏳ Running full pipeline...")
        data = parse_resume_text(SAMPLE_RESUME)
        display_resume(data)

        print("\n\n" + "="*60)
        print("JOB MATCHING RESULTS")
        print("="*60)

        for key, job in SAMPLE_JOBS.items():
            print(f"\n{'='*40}")
            print(f"📋 {job['title']}")
            print('='*40)
            match = match_resume_to_job(data, job["description"])
            display_job_match(match, data.get("full_name", "Candidate"))

        # Save everything
        with open("full_analysis.json", "w") as f:
            json.dump({"resume": data}, f, indent=2)
        print("\n\n💾 Full analysis saved to full_analysis.json")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()