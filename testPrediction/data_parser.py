from lxml import etree as ET
import pandas as pd

# Use the same categories as your training script
categories = {
    "road_and_infrastructure_maintenance": [
        "road works", "road work", "emergency repairing works", "emergency repair of road surface",
        "repair works", "drainage works", "slope maintenance works", "slope stabilisation works",
        "light rail repair works", "emergency tram track renewal", "road surface cleansing", "inspection", "emergency works"
    ],
    "road_incidents_and_hazards": [
        "heavy traffic", "traffic accident", "vehicle breakdown", "vehicle on fire",
        "road subsidence", "stagnant water on road", "oil stain on road", "obstacles on road",
        "traffic lights failure"
    ],
    "environmental_and_safety_incidents": [
        "amber rainstorm warning signal", "tropical cyclone", "flooding", "landslide",
        "chemical spillage", "suspected gas leakage", "gas leak", "fallen object",
        "fallen scaffolding", "dangerous hanging object", "object in dangerous position",
        "overhanging object", "dangerous air-conditioner", "dangerous building structure",
        "dangerous scaffolding", "dangerous signboard", "concrete spalling", "fire",
        "animal found", "person in dangerous position", "watermain burst"
    ]
}


def assign_category(eng_text, incident_detail_raw):
    text = (str(eng_text) + " " + str(incident_detail_raw)).lower()
    for cat, keywords in categories.items():
        if any(kw in text for kw in keywords):
            return cat
    return None


def parse_xml(file_path):
    records = []

    def get_text(elem, default=''):
        return elem.text.strip() if elem is not None and elem.text is not None else default

    try:
        for event, elem in ET.iterparse(file_path, events=("end",)):
            if elem.tag == "message":
                record = {
                    'incident_number': get_text(elem.find('INCIDENT_NUMBER'), 'Unknown'),
                    'msg_id': get_text(elem.find('ID'), 'Unknown'),
                    'eng_text': get_text(elem.find('CONTENT_EN'), ''),
                    'location': get_text(elem.find('LOCATION_EN'), 'Unknown'),
                    'status': get_text(elem.find('INCIDENT_STATUS_EN'), 'Unknown'),
                    'time': get_text(elem.find('ANNOUNCEMENT_DATE'), ''),
                    'incident_detail_raw': get_text(elem.find('INCIDENT_DETAIL_EN'), '')
                }
                processed = process_incident(record)
                if processed:
                    records.append(processed)
                elem.clear()
    except ET.ParseError as e:
        print(f"XML Parse Error: {e}")
        return pd.DataFrame()

    return pd.DataFrame(records)


def process_incident(incident):
    category = assign_category(incident['eng_text'], incident['incident_detail_raw'])
    if not category or category in {"transportation_disruptions", "special_events_and_ceremonies"}:
        return None

    eng_lower = incident['eng_text'].lower()

    traffic_density = ('High' if any(w in eng_lower for w in ['congested', 'heavy traffic', 'jam'])
                       else 'Medium' if 'busy' in eng_lower else 'Low')

    record = {
        'incident_number': incident['incident_number'],
        'eng_text': incident['eng_text'],
        'location': incident['location'],
        'status': incident['status'],
        'time': incident['time'],
        'incident_type': category,
        'traffic_density': traffic_density,
        'is_start': incident['status'] in ['NEW', 'UPDATED'],
        'is_end': incident['status'] == 'CLOSED'
    }
    return record