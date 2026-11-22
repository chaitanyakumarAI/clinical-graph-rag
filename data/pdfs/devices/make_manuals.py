"""
Generate the sample PDFs for the device troubleshooting domain.

    python data/pdfs/devices/make_manuals.py

Three short, synthetic manuals for fictional products (written for testing,
not real product documentation). Like the medical sample set, some facts link
the documents, so multi-hop questions have to combine them:
  - washer error E60 is caused by a router setting described in the router guide
  - the CH-65 charger from the laptop guide also powers the router
Every expected answer in TEST_QUESTIONS.md is stated in these texts.
"""

from __future__ import annotations
import os

import fitz  # PyMuPDF

HERE = os.path.dirname(os.path.abspath(__file__))

MANUALS = {
    "aquawash7_washer_manual.pdf": ("AquaWash 7 Washing Machine - Troubleshooting Manual", [
        ("About this manual", """
This manual covers the AquaWash 7 washing machine (model AW7-1400). The AquaWash 7 has these main
components: the drum, the door lock, the drain pump, the drain filter, the water inlet valve, the
control board and a Wi-Fi module for remote start from the AquaWash app."""),
        ("Safety", """
Always unplug the machine and turn off the water taps before opening the drain filter or removing
any panel. There is a risk of electric shock.
Water in the drain filter can be hot after a 60 °C or 90 °C wash. Let the machine cool for 2 hours
before opening the drain filter."""),
        ("Error E21 - water does not drain", """
The display shows E21 when water does not drain within 6 minutes. E21 indicates a clogged drain
filter in most cases. A kinked drain hose or a failed drain pump can also produce E21.
Fix 1 - clean the drain filter: unplug the machine, place a towel and a shallow tray on the floor,
open the kickplate at the bottom right, unscrew the drain filter anticlockwise, remove lint, coins
and hair, rinse the filter under the tap and screw it back in firmly.
Fix 2 - if E21 is still shown after cleaning, check the drain hose for kinks behind the machine.
Fix 3 - if E21 persists, replace the drain pump with replacement part DP-21. Replacing the drain
pump requires a Phillips PH2 screwdriver and a Torx T20 screwdriver.
Prevention: cleaning the drain filter once a month prevents E21. Running the Drum Clean program once
a month also prevents clogging."""),
        ("Error E10 - water does not fill", """
E10 indicates that the machine cannot fill with water. Causes: the water tap is closed, the water
pressure is too low, the filter screen in the inlet hose is blocked, or the water inlet valve is
faulty. Fix: open the water tap fully. If E10 remains, clean the inlet hose filter screen with a soft
brush; removing the screen requires pliers. If the inlet valve is faulty, replace it with part IV-10."""),
        ("Error E35 - door does not lock", """
E35 indicates that the door lock did not engage. Causes: the door is not fully closed, laundry is
caught in the door seal, or the door lock is worn. Fix: close the door firmly and remove any laundry
from the seal. A worn door lock is replaced with part DL-7 by a service technician."""),
        ("Ub - unbalanced load", """
The display shows Ub and the spin stops when the load is unbalanced, often with strong vibration.
Causes: a single heavy item such as a bath mat, or the machine is not level. Fix: redistribute the
laundry or add more items, then restart the spin. If the machine is not level, adjust the feet with
a 17 mm spanner."""),
        ("Error E60 - Wi-Fi setup failed", """
E60 indicates that Wi-Fi setup failed. The AquaWash 7 Wi-Fi module supports only 2.4 GHz networks.
A router that combines its 2.4 GHz and 5 GHz bands under one network name (band steering) can push
the washer to the 5 GHz band, which produces E60.
Fix: give the router's 2.4 GHz band its own network name and repeat setup in the AquaWash app. On a
Nimbus X2 router, turn off Smart Connect to do this."""),
        ("Other problems", """
Laundry smells musty: caused by detergent residue and biofilm from frequent low-temperature washes.
Fix: run the Drum Clean program at 90 °C and leave the door ajar after each wash.
Very long cycle time: the Eco 40-60 program produces cycle times of up to 3 hours 30 minutes. This is
normal; choose the Quick 30 program when time matters."""),
        ("Replacement parts", """
DP-21 drain pump: replaces the drain pump. Compatible with the AquaWash 7 and the AquaWash 8.
IV-10 water inlet valve: replaces the water inlet valve. Compatible with the AquaWash 7.
DL-7 door lock: replaces the door lock. Compatible with the AquaWash 7.
FH-3 inlet hose filter screen: replaces the inlet hose filter screen."""),
    ]),

    "nimbus_x2_router_guide.pdf": ("Nimbus X2 Wi-Fi 6 Router - Setup and Troubleshooting Guide", [
        ("About the Nimbus X2", """
The Nimbus X2 is a Wi-Fi 6 router with a blue WAN port, four LAN ports, an LED indicator, a 2.4 GHz
radio, a 5 GHz radio and a USB-C power input. Its firmware is updated from the Nimbus app.
Power: the Nimbus X2 accepts the PA-30 30 W USB-C power adapter or any USB-C Power Delivery charger
rated 30 W or more, such as the CH-65 65 W charger."""),
        ("Safety", """
Use only USB-C power adapters rated 30 W or more. An underpowered adapter causes random reboots.
Do not unplug the router during a firmware update; doing so can corrupt the firmware.
Do not use the router in bathrooms or near water."""),
        ("LED indicator", """
Solid white: the router is online. Pulsing white: the router is starting.
Blinking red LED: indicates there is no internet connection on the WAN port. Causes: a loose or
faulty WAN cable, the modem needs a restart, or an outage at the internet provider.
Fix: check that the cable is in the blue WAN port, then restart the modem and the router: switch the
modem off for 30 seconds, switch it on, wait two minutes, then restart the router. If the LED is
still blinking red, contact your internet provider.
Solid red LED: indicates a firmware failure, usually caused by an interrupted firmware update (power
loss during the update). Fix: firmware recovery. Hold the reset button with a paperclip while
switching the router on, keep holding for 10 seconds, then restore the firmware from the Nimbus app."""),
        ("Slow or dropping Wi-Fi", """
Slow Wi-Fi far from the router is usually caused by the short range of the 5 GHz band and by walls.
Channel interference from neighbouring networks also produces slow speeds and dropouts.
Fix: move the router to a central, raised position. In Settings > Wireless, change the 5 GHz channel
width from 160 MHz to 80 MHz and turn on automatic channel selection."""),
        ("Smart devices cannot connect", """
Many smart appliances, such as washing machines and smart plugs, support only 2.4 GHz Wi-Fi.
Smart Connect (band steering) combines the 2.4 GHz and 5 GHz bands under one network name and can
steer these devices to 5 GHz, so their setup fails.
Fix: turn off Smart Connect in Settings > Wireless and give the 2.4 GHz band its own network name.
Then connect the smart device to the 2.4 GHz network."""),
        ("Random reboots and overheating", """
Random reboots are caused by an underpowered power adapter, by blocked ventilation, or by outdated
firmware. Fix: use an adapter rated 30 W or more; keep 10 cm of free space around the router and do
not stack other devices on it; turn on the Auto-update setting so firmware stays current.
Keeping Auto-update on prevents reboots caused by known firmware bugs."""),
        ("Factory reset", """
A factory reset fixes most configuration problems. Hold the reset button with a paperclip for 10
seconds while the router is on. Warning: a factory reset erases all settings, including the Wi-Fi
network name and password."""),
    ]),

    "volta14_laptop_service_guide.pdf": ("Volta 14 Laptop - Service and Troubleshooting Guide", [
        ("About the Volta 14", """
The Volta 14 laptop contains a 56 Wh battery, a cooling fan, a heat sink, an SSD, two RAM slots, a
USB-C charging port and the BIOS. Power settings and Battery Care are in the Volta Center app."""),
        ("Safety before opening the laptop", """
Before removing the bottom panel: shut the laptop down, unplug the charger and disconnect the battery
connector. Wear an anti-static (ESD) wrist strap to protect the components.
Never puncture, press or charge a swollen battery. A swollen battery is a fire risk."""),
        ("Overheating and sudden shutdowns", """
The Volta 14 overheats and shuts down during heavy use mainly because dust blocks the cooling fan and
the air vents. Dried thermal paste (after about three years) and using the laptop on soft surfaces,
which block the bottom vents, also cause overheating. The Performance power mode increases heat.
Fix 1 - clean the fan and vents: remove the bottom panel and blow out the dust with compressed air.
This requires a Phillips #0 screwdriver and a can of compressed air.
Fix 2 - use the laptop on a hard, flat surface, and switch the power mode from Performance to
Balanced in Volta Center.
Fix 3 - dried thermal paste is replaced by a service technician.
If the fan makes a grinding noise, the fan is worn: replace it with the FN-14 cooling fan."""),
        ("Battery does not charge", """
If the charging LED stays off, the cause is usually a charger below 45 W: the Volta 14 needs a USB-C
Power Delivery charger of 45 W or more, and the CH-65 65 W charger is recommended. A worn battery
(below 60 % capacity, after about 800 charge cycles) and a damaged USB-C port also stop charging.
Fix: charge with the CH-65 charger. Replace a worn battery with the BT-14 battery.
Battery stops charging at 80 %: this is produced by the Battery Care setting, not by a fault. Turn
off Battery Care in Volta Center to charge to 100 %."""),
        ("Swollen battery", """
A bulging case or a lifting trackpad indicates a swollen battery, caused by an aging battery and heat.
Stop using the laptop immediately and have the battery replaced with a BT-14 battery at a service
centre. Do not charge it."""),
        ("Beep codes at startup", """
Three beeps with a black screen indicate that the RAM is not detected, usually because a RAM module is
loose. Fix: reseat the RAM module. This requires a Phillips #0 screwdriver and an ESD wrist strap.
Five beeps indicate a corrupted BIOS. Fix: start BIOS recovery by holding Fn+B while pressing the
power button."""),
        ("Replacement parts", """
BT-14 battery: replaces the battery. Compatible with the Volta 14 and the Volta 14 Pro.
FN-14 cooling fan: replaces the cooling fan. Compatible with the Volta 14.
CH-65 65 W USB-C charger: compatible with the Volta 14 laptop and with the Nimbus X2 router."""),
    ]),
}


def write_pdf(path: str, title: str, sections) -> int:
    doc = fitz.open()
    margin, width, height = 56, 595, 842          # A4 in points
    page, y = doc.new_page(width=width, height=height), margin

    def new_page():
        nonlocal page, y
        page, y = doc.new_page(width=width, height=height), margin

    page.insert_text((margin, y + 16), title, fontsize=16, fontname="helv")
    y += 40
    for heading, body in sections:
        text = " ".join(line.strip() for line in body.strip().splitlines())
        text = text.replace(" Fix ", "\nFix ").replace(" Prevention:", "\nPrevention:")
        needed = 24 + 14 * (len(text) // 85 + text.count("\n") + 2)
        if y + needed > height - margin:
            new_page()
        for attempt in range(2):
            rect = fitz.Rect(margin, y + 22, width - margin, height - margin)
            # insert_textbox writes nothing and returns < 0 when the text does not fit
            rest = page.insert_textbox(rect, text, fontsize=10, fontname="helv", lineheight=1.35)
            if rest >= 0:
                break
            if attempt:
                raise ValueError(f"section '{heading}' is longer than a page")
            new_page()
        page.insert_text((margin, y + 12), heading, fontsize=12, fontname="hebo")
        y = height - margin - rest + 12
    doc.save(path)
    pages = doc.page_count
    doc.close()
    return pages


if __name__ == "__main__":
    for name, (title, sections) in MANUALS.items():
        n = write_pdf(os.path.join(HERE, name), title, sections)
        print(f"wrote {name} ({n} pages)")
