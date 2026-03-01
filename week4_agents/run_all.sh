#!/bin/bash
cd /Users/chetanjain/Desktop/python/week1/week4_agents

echo "### RUNNING TASK 3 ###"
../venv/bin/python main.py << 'INP'
2
3
INP

echo "### RUNNING INTERACTIVE TASKS ###"
../venv/bin/python main.py << 'INP'
3
How much would I have if I invested $500/month for 10 years at 7% annual return?
Search for what skills AI engineers need in 2025
Write and run code to find all prime numbers under 100
quit
INP
