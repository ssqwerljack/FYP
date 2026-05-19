import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog
import xml.etree.ElementTree as ET
from io import StringIO


def import_xml():
    file_paths = filedialog.askopenfilenames(title="Select XML Files",
                                             filetypes=[("XML Files", "*.xml"), ("All Files", "*.*")])
    if file_paths:
        combined_root = ET.Element('body', {
            'xmlns:xsi': 'http://www.w3.org/2001/XMLSchema-instance',
            'xsi:schemaLocation': 'http://data.one.gov.hk/td http://data.one.gov.hk/xsd/td/specialtrafficnews.xsd'
        })

        for file_path in file_paths:
            try:
                tree = ET.parse(file_path)
                root = tree.getroot()

                for message in root.findall('message'):
                    incident_heading_en = message.find('INCIDENT_HEADING_EN').text or ''
                    print('ok')

                    # Filter for MTR accidents
                    if 'Road Incident' in incident_heading_en :
                        combined_root.append(message)  # Append each message to the combined root

            except Exception as e:
                messagebox.showerror("File Error", f"Error loading file {file_path}: {e}")

        # Convert the combined XML structure to a string
        output_xml = ET.tostring(combined_root, encoding='utf-8', method='xml').decode('utf-8')

        # Output the combined results
        output_text.delete("1.0", tk.END)
        output_text.insert(tk.END, output_xml)

        # Save to output.xml
        save_to_file(output_xml)


def save_to_file(content):
    with open('data-23-25.xml', 'w', encoding='utf-8') as file:
        file.write(content)
    messagebox.showinfo("Success", "Combined data saved to data-23-25.xml")


# Create the main window
root = tk.Tk()
root.title("XML Combine Tool")

# Input Area
input_label = tk.Label(root, text="Input XML")
input_label.pack()

input_text = scrolledtext.ScrolledText(root, width=80, height=10)
input_text.pack()

# Action Buttons
import_button = tk.Button(root, text="Import XML", command=import_xml)
import_button.pack()

# Output Area
output_label = tk.Label(root, text="Combined XML Output")
output_label.pack()

output_text = scrolledtext.ScrolledText(root, width=80, height=10)
output_text.pack()

# Run the application
root.mainloop()