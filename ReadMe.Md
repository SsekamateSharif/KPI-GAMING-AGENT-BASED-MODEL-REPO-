
# KPI Gaming in a Service Organization

Agent-Based Model (ABM)


## Project Overview

This project presents an agent-based simulation that analyzes the effects of performance-based incentives in a service organization. The model focuses on a single KPI — tickets closed per day — and examines how workers’ strategic responses to this metric influence productivity, work quality, customer satisfaction, and long-term demand.

The model is implemented in **Python** and strictly follows **Object-Oriented Programming (OOP) principles**, ensuring modularity, clarity, and extensibility.

## Business Context

A service company processes incoming tickets such as customer support requests, bug reports, or claims. Management introduces a KPI measuring the number of tickets closed per day. Workers can improve their KPI performance by closing tickets faster, but doing so reduces the quality of work.

Lower quality increases the likelihood of defects, which later require rework. Rework consumes future worker capacity and negatively impacts customer satisfaction. Over time, dissatisfied customers may churn, reducing future ticket arrivals and overall business performance.

## Model Description

### Time

The simulation operates in discrete time steps representing days and runs for a fixed number of days T.

### Agents

Workers are the primary agents in the model. In the baseline implementation, workers are homogeneous. Each worker has a fixed daily capacity (e.g., eight working hours per day).

Each day, workers allocate effort between two competing activities:

* Measured output, representing speed and ticket closures
* Unmeasured quality, representing careful work, testing, and documentation

Increasing effort toward measured output raises KPI performance but lowers quality.

### Work Items (Tickets)

Tickets arrive stochastically each day. A completed ticket may either be successful or defective. Defective tickets generate rework after a delay.

Rework consumes worker capacity. In the baseline model, rework does not contribute to the KPI, creating an incentive distortion.

### Customers

Customers are modeled at an aggregate level using a customer satisfaction variable. Defects and rework reduce satisfaction. Lower satisfaction increases customer churn, which reduces the future ticket arrival rate and represents declining demand and revenue.

## Key Assumptions

Workers respond rationally to incentives. Quality requires time and effort. Defects occur probabilistically as a function of quality investment. Management observes only the KPI, not actual quality. Customer satisfaction directly affects future demand.

## Implementation Details

The model is written in **Python** and structured using **Object-Oriented Programming**. Core entities such as workers, tickets, and the simulation environment are represented as classes with clearly defined responsibilities and interactions.

This design allows:

* Clear separation of concerns
* Easy modification of behavioral rules
* Extension to heterogeneous agents or alternative incentive schemes

## Model Outputs

The simulation tracks:

* Tickets closed per day
* Defect and rework rates
* Worker capacity utilization
* Customer satisfaction
* Customer churn
* Ticket arrival rates

These outputs allow comparison between short-term KPI performance and long-term organizational outcomes.

## Experimental Use

The model can be used to evaluate:

* Different incentive strengths
* Policies where rework does or does not count toward the KPI
* Quality penalties or rewards
* Changes in demand volatility

 Learning Objectives

This project demonstrates the application of agent-based modeling and numerical simulation to organizational systems. It highlights how poorly designed KPIs can lead to gaming behavior and long-term performance degradation despite short-term improvements.



 Author

SSEKAMATE SHARIF 

