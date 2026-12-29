"""Ground-truth pairs against the fictional maintenance corpus."""
DATASET_NAME = "plantdesk-maintenance-qa-v1"
TEST_CASES = [
    {"question":"How quickly must a P1 work order be acknowledged?", "answer":"Within 15 minutes, acknowledgement not restoration."},
    {"question":"What details are needed to open a work order?", "answer":"Asset tag, observed symptom, location, requesting department, and requested completion date."},
    {"question":"How often is the preventive maintenance schedule published?", "answer":"Every Monday as a rolling four-week schedule."},
    {"question":"How far can a planned PM task be deferred?", "answer":"Once by up to 7 calendar days with planner and area owner approval; mandatory tasks cannot use this route."},
    {"question":"What is the PM compliance target?", "answer":"95 percent."},
    {"question":"Average demand is 4 per day, lead time 12 days and safety stock 10. What is the reorder point?", "answer":"58 units (4 × 12 + 10)."},
    {"question":"How frequently are A-class spare parts cycle counted?", "answer":"Monthly."},
    {"question":"Who must be notified when a critical spare has zero available stock?", "answer":"The maintenance planner and procurement lead within 30 minutes."},
    {"question":"When must the critical spares register be reviewed?", "answer":"Every quarter."},
    {"question":"Who approves a INR 40,000 requisition?", "answer":"The budget owner and procurement manager."},
    {"question":"When is a delivery delay escalated?", "answer":"When it exceeds 2 business days."},
    {"question":"Within what time must a receiving exception be created?", "answer":"One business day."},
    {"question":"When must a recurring failure review be opened?", "answer":"When the same failure category occurs three times for the same asset within 90 calendar days."},
    {"question":"How is MTTR calculated?", "answer":"Total recorded repair duration divided by the number of repair events; undefined if zero events."},
    {"question":"When is the shutdown work-list freeze?", "answer":"14 calendar days before the planned shutdown date."},
    {"question":"When should the planned contractor attendance schedule be shared?", "answer":"At least two business days before planned work, except approved urgent requests."}
]
