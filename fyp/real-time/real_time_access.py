import requests
import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom
import schedule
import time
import logging
from datetime import datetime, timezone
import os
import pytz

# Verify schedule module
try:
    schedule.every
except AttributeError:
    raise ImportError(
        "The 'schedule' module is not correctly installed or is being shadowed. Ensure 'pip install schedule' is run and no local file is named 'schedule.py'.")

# Configure logging
logging.basicConfig(
    filename='traffic_news.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Dictionary to track the latest status of each incident number
incident_status_tracker = {}
output_xml_file = "traffic_news_output.xml"


def pretty_print_xml(tree):
    """Format the XML tree with newlines between elements using minidom."""
    xml_str = ET.tostring(tree.getroot(), encoding='unicode')
    parsed = minidom.parseString(xml_str)
    # Use toprettyxml with indent to add newlines between elements
    pretty_xml = parsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8')
    # Remove extra blank lines and ensure only one newline between elements
    lines = [line.rstrip() for line in pretty_xml.splitlines() if line.strip()]
    return '\n'.join(lines)


def parse_datetime(date_str):
    """Parse ISO datetime string to timezone-aware datetime object (HKT)."""
    if date_str is None:
        return None
    # Treat as HKT (UTC+8) since XML timestamps lack offset and are local
    naive_dt = datetime.fromisoformat(date_str.replace('Z', ''))
    local_tz = pytz.timezone('Asia/Hong_Kong')
    return local_tz.localize(naive_dt)


def initialize_output_xml():
    """Initialize the output XML file with the root element if it doesn't exist."""
    if not os.path.exists(output_xml_file):
        root = ET.Element("list", attrib={
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:schemaLocation": "https://www.td.gov.hk/en/special_news/trafficnews.xsd"
        })
        tree = ET.ElementTree(root)
        with open(output_xml_file, 'w', encoding='utf-8') as f:
            f.write(pretty_print_xml(tree))


def remove_from_output_xml(incident_number):
    """Remove all messages with the specified incident number from the output XML."""
    if not os.path.exists(output_xml_file):
        return
    try:
        tree = ET.parse(output_xml_file)
        root = tree.getroot()
        modified = False
        for message in root.findall('.//message'):
            if message.find('INCIDENT_NUMBER').text == incident_number:
                root.remove(message)
                modified = True
        if modified:
            with open(output_xml_file, 'w', encoding='utf-8') as f:
                f.write(pretty_print_xml(tree))
            logging.info(f"Removed all messages with INCIDENT_NUMBER {incident_number} from {output_xml_file}")
    except ET.ParseError as e:
        logging.error(f"Error parsing output XML: {e}")
    except Exception as e:
        logging.error(f"Error removing messages from XML: {e}")


def cleanup_old_resolved():
    """Clean up Road Incident messages: CLOSED immediately, 're-opened'/reopened after 3 hours, or others after 24 hours."""
    if not os.path.exists(output_xml_file):
        return
    try:
        tree = ET.parse(output_xml_file)
        root = tree.getroot()
        local_tz = pytz.timezone('Asia/Hong_Kong')
        now = datetime.now(local_tz)
        to_remove = []
        for message in root.findall('.//message'):
            incident_number = message.find('INCIDENT_NUMBER').text
            heading_en = message.find('INCIDENT_HEADING_EN').text
            # Skip non-road incidents
            if heading_en != "Road Incident":
                logging.info(f"Skipping incident {incident_number}: not a Road Incident (heading: {heading_en})")
                continue
            status_en = message.find('INCIDENT_STATUS_EN').text
            content_en = message.find('CONTENT_EN').text
            ann_date_str = message.find('ANNOUNCEMENT_DATE').text
            reason = None
            ann_date = None
            if ann_date_str:
                ann_date = parse_datetime(ann_date_str)

            if status_en == "CLOSED" and ann_date:
                reason = "CLOSED"
                age_threshold = 0  # Hours
            elif ('re-opened' in content_en.lower() or 'reopened' in content_en.lower()) and ann_date:
                reason = "re-opened/reopened in CONTENT_EN"
                age_threshold = 3  # Hours
            else:
                reason = "outdated information"
                age_threshold = 24  # Hours

            if reason and ann_date and (now - ann_date).total_seconds() / 3600 > age_threshold:
                to_remove.append(incident_number)
                logging.info(f"Old {reason} incident {incident_number} over {age_threshold} hours, removing from XML")

        # Remove unique incident numbers
        for inc_num in set(to_remove):
            remove_from_output_xml(inc_num)
            logging.info(f"Removed incident {inc_num} from XML during cleanup")
    except ET.ParseError as e:
        logging.error(f"Error parsing output XML for cleanup: {e}")
    except Exception as e:
        logging.error(f"Error in cleanup_old_resolved: {e}")


def append_to_output_xml(message_data):
    """Append a message to the output XML file with interleaved English and Chinese fields."""
    try:
        tree = ET.parse(output_xml_file) if os.path.exists(output_xml_file) else ET.ElementTree(ET.Element("list"))
        root = tree.getroot()

        # Remove existing messages with the same incident number
        incident_number = message_data['INCIDENT_NUMBER']
        for existing_message in root.findall('.//message'):
            if existing_message.find('INCIDENT_NUMBER').text == incident_number:
                root.remove(existing_message)

        # Create new message element with interleaved fields
        message = ET.SubElement(root, "message")

        # Define the order of fields with interleaving
        field_order = [
            'INCIDENT_NUMBER',
            'INCIDENT_HEADING_EN', 'INCIDENT_HEADING_CN',
            'INCIDENT_DETAIL_EN', 'INCIDENT_DETAIL_CN',
            'LOCATION_EN', 'LOCATION_CN',
            'DISTRICT_EN', 'DISTRICT_CN',
            'DIRECTION_EN', 'DIRECTION_CN',
            'ANNOUNCEMENT_DATE',
            'INCIDENT_STATUS_EN', 'INCIDENT_STATUS_CN',
            'NEAR_LANDMARK_EN', 'NEAR_LANDMARK_CN',
            'BETWEEN_LANDMARK_EN', 'BETWEEN_LANDMARK_CN',
            'ID',
            'CONTENT_EN', 'CONTENT_CN',
            'LATITUDE', 'LONGITUDE'
        ]

        # Add fields in the specified order
        for key in field_order:
            elem = ET.SubElement(message, key)
            elem.text = message_data.get(key, "") if message_data.get(key) is not None else ""

        # Write updated XML to file with pretty printing
        with open(output_xml_file, 'w', encoding='utf-8') as f:
            f.write(pretty_print_xml(tree))
    except ET.ParseError as e:
        logging.error(f"Error parsing output XML for append: {e}")
    except Exception as e:
        logging.error(f"Error appending to XML: {e}")


def fetch_traffic_news():
    url = "https://www.td.gov.hk/tc/special_news/trafficnews.xml"
    try:
        # Fetch XML data
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        # Parse XML
        root = ET.fromstring(response.content)

        # Process each message in the XML
        for message in root.findall('.//message'):
            # Extract message data
            incident_number = message.find('INCIDENT_NUMBER').text
            incident_status_en = message.find('INCIDENT_STATUS_EN').text
            content_en = message.find('CONTENT_EN').text
            heading_en = message.find('INCIDENT_HEADING_EN').text

            # Skip non-road incidents
            if heading_en != "Road Incident":
                logging.info(f"Skipping non-road incident {incident_number}: {heading_en}")
                continue

            # Skip processing if this incident number is already marked as CLOSED
            if incident_number in incident_status_tracker and incident_status_tracker[incident_number]['status'] == 'CLOSED':
                logging.info(f"Skipping outdated incident {incident_number} (already CLOSED)")
                continue

            # Collect all relevant fields
            message_data = {
                'INCIDENT_NUMBER': incident_number,
                'INCIDENT_HEADING_EN': message.find('INCIDENT_HEADING_EN').text,
                'INCIDENT_HEADING_CN': message.find('INCIDENT_HEADING_CN').text,
                'INCIDENT_DETAIL_EN': message.find('INCIDENT_DETAIL_EN').text,
                'INCIDENT_DETAIL_CN': message.find('INCIDENT_DETAIL_CN').text,
                'LOCATION_EN': message.find('LOCATION_EN').text,
                'LOCATION_CN': message.find('LOCATION_CN').text,
                'DISTRICT_EN': message.find('DISTRICT_EN').text if message.find('DISTRICT_EN') is not None else "",
                'DISTRICT_CN': message.find('DISTRICT_CN').text if message.find('DISTRICT_CN') is not None else "",
                'DIRECTION_EN': message.find('DIRECTION_EN').text if message.find('DIRECTION_EN') is not None else "",
                'DIRECTION_CN': message.find('DIRECTION_CN').text if message.find('DIRECTION_CN') is not None else "",
                'ANNOUNCEMENT_DATE': message.find('ANNOUNCEMENT_DATE').text,
                'INCIDENT_STATUS_EN': incident_status_en,
                'INCIDENT_STATUS_CN': message.find('INCIDENT_STATUS_CN').text,
                'NEAR_LANDMARK_EN': message.find('NEAR_LANDMARK_EN').text if message.find('NEAR_LANDMARK_EN') is not None else "",
                'NEAR_LANDMARK_CN': message.find('NEAR_LANDMARK_CN').text if message.find('NEAR_LANDMARK_CN') is not None else "",
                'BETWEEN_LANDMARK_EN': message.find('BETWEEN_LANDMARK_EN').text if message.find('BETWEEN_LANDMARK_EN') is not None else "",
                'BETWEEN_LANDMARK_CN': message.find('BETWEEN_LANDMARK_CN').text if message.find('BETWEEN_LANDMARK_CN') is not None else "",
                'ID': message.find('ID').text,
                'CONTENT_EN': content_en,
                'CONTENT_CN': message.find('CONTENT_CN').text,
                'LATITUDE': message.find('LATITUDE').text if message.find('LATITUDE') is not None else "",
                'LONGITUDE': message.find('LONGITUDE').text if message.find('LONGITUDE') is not None else ""
            }

            # Log the incident details
            log_message = (
                f"Incident: {incident_number}, "
                f"Heading: {message_data['INCIDENT_HEADING_EN']}, "
                f"Detail: {message_data['INCIDENT_DETAIL_EN']}, "
                f"Location: {message_data['LOCATION_EN']}, "
                f"Direction: {message_data['DIRECTION_EN']}, "
                f"Date: {message_data['ANNOUNCEMENT_DATE']}, "
                f"Status: {incident_status_en}, "
                f"Landmark: {message_data['NEAR_LANDMARK_EN']}, "
                f"Content: {content_en}"
            )
            logging.info(log_message)

            # Handle CLOSED or messages with 're-opened'/'reopened' status
            if incident_status_en == "CLOSED" or ('re-opened' in content_en.lower() or 'reopened' in content_en.lower()):
                incident_status_tracker[incident_number] = {
                    'status': 'CLOSED',
                    'announcement_date': message_data['ANNOUNCEMENT_DATE']
                }
                logging.info(
                    f"Incident {incident_number} is {'CLOSED' if incident_status_en == 'CLOSED' else 're-opened/reopened in CONTENT_EN'} , removing from XML")
                remove_from_output_xml(incident_number)
                continue

            # Update tracker for non-CLOSED messages
            incident_status_tracker[incident_number] = {
                'status': incident_status_en,
                'announcement_date': message_data['ANNOUNCEMENT_DATE']
            }

            # Append non-CLOSED messages to XML
            append_to_output_xml(message_data)

            # Check for specific incident
            if incident_number == "IN-25-05824":
                logging.info(f"Found target incident IN-25-05824: {message_data['CONTENT_EN']}")

        # After processing new messages, perform cleanup for old resolved messages
        cleanup_old_resolved()

    except requests.exceptions.RequestException as e:
        logging.error(f"Error fetching XML: {e}")
    except ET.ParseError as e:
        logging.error(f"Error parsing XML: {e}")
    except Exception as e:
        logging.error(f"Unexpected error: {e}")


def main():
    # Initialize the output XML file
    initialize_output_xml()

    # Schedule the fetch_traffic_news function to run every minute
    try:
        schedule.every(1).minutes.do(fetch_traffic_news)
    except AttributeError as e:
        logging.error(f"Failed to schedule task: {e}")
        raise

    logging.info("Starting traffic news fetcher...")

    # Run indefinitely
    while True:
        schedule.run_pending()
        time.sleep(0.5)


if __name__ == "__main__":
    main()