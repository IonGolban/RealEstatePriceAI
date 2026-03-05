import csv
import os
import requests
import time
import random
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from typing import List, Dict, Any

CSV_FILENAME = "storia_property_data.csv"

IMAGE_FOLDER = "apartamente_storia"

BASE_URL_STORIA = "https://www.storia.ro"

FIELDNAMES = [
    "Apartment_ID",
    "Title",
    "Price",
    "Location",
    "Suprafață utilă",
    "Numărul de camere",
    "Încălzire",
    "Etaj",
    "Chirie",
    "Stare",
    "Tip proprietate",
    "Forma de proprietate",
    "Liber de la",
    "Tip vânzător",
    "Informații suplimentare",
    "Details",
    "Image_Path_Local",
    "URL"
]

def get_csv_writer(filename: str, fieldnames: List[str]):
    """Opens file in append mode and returns a csv.DictWriter, writing the header only if the file is new."""

    file_exists = os.path.exists(filename)
    write_header = not file_exists or os.path.getsize(filename) == 0
    csvfile = open(filename, 'a', encoding='utf-8', newline='')
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')


    if write_header:
        writer.writeheader()

    return csvfile, writer


def write_data_to_csv(data_row: Dict[str, Any], filename: str, fieldnames: List[str]):
    """Appends a single dictionary row to the CSV file."""

    if not data_row:
        print("Error: Empty data row received.")
        return

    try:
        csvfile, writer = get_csv_writer(filename, fieldnames)
        with csvfile:
            row_to_write = {field: data_row.get(field, "N/A") for field in fieldnames}
            writer.writerow(row_to_write)

    except IOError:
        print(f"Error: Could not write to file {filename}.")
    except Exception as e:
        print(f"An unexpected error occurred during CSV write: {e}")


def download_images(driver, folder_path: str, ap_id: int):
    """
    Finds and downloads all image sources within the main content of the apartment page.
    Returns the local path of the subfolder.
    """

    image_paths = []
    ap_folder = os.path.join(folder_path, f"apartament_{ap_id}")
    if not os.path.exists(ap_folder):
        os.makedirs(ap_folder)


    try:
        image_elements = driver.find_elements(By.TAG_NAME, "img")
        img_sources = [
            img.get_attribute("src") for img in image_elements
            if img.get_attribute("src") and "no-photo" not in img.get_attribute("src")
            and img.size['width'] > 50 and img.size['height'] > 50
        ]

    except Exception as e:
        print(f"Could not find images on page: {e}")
        return ""


    for i, source in enumerate(img_sources):
        if not source:
            continue

        try:

            response = requests.get(source, stream=True, timeout=15)
            response.raise_for_status()
            local_filename = os.path.join(ap_folder, f"image_{i+1}.jpg")

            with open(local_filename, "wb") as file:
                file.write(response.content)

            image_paths.append(local_filename)

        except requests.exceptions.RequestException:
            continue


    return ap_folder


def scroll_in_increments(driver, num_steps=5, step_delay=0.5):

    """
    Scrolls the page incrementally in 'num_steps' sections to trigger lazy loading.
    """

    try:
        total_height = driver.execute_script("return document.body.scrollHeight")
        step_distance = total_height / num_steps



        for i in range(1, num_steps + 1):
            target_position = int(step_distance * i)
            driver.execute_script(f"window.scrollTo(0, {target_position});")
            time.sleep(step_delay + random.uniform(0.1, 0.5))

    except Exception as e:

        print(f"Error during incremental scrolling: {e}")


def get_detailed_fields(parent_element) -> Dict[str, str]:
    """
    Extracts all key-value pairs from the property details table,
    searching only within the provided parent_element by looking for key elements
    and their immediate following sibling (the value).
    """
    details = {}
    try:
        key_elements = parent_element.find_elements(
            By.CSS_SELECTOR, '[data-sentry-element="ItemGridContainer"] [data-sentry-element="Item"]'
        )

        for key_element in key_elements:
            try:
                key = key_element.text.strip().replace(':', '')
                value_element = key_element.find_element(By.XPATH, "following-sibling::div[1]")
                value = value_element.text.strip()

                if key and value:
                    details[key] = value

            except:
                continue

    except Exception:
        # Failed to find ItemGridContainer or other structural error
        pass

    return details

def get_property_data(driver, ap_id: int):
    """
    Extracts all property data (generic and detailed) from the apartment details page.
    Generic fields search the entire page (driver) for reliability.
    """
    data = {"Apartment_ID": ap_id}
    AD_DETAILS_BASE_LOCATOR = (By.CSS_SELECTOR, '[data-sentry-component="AdDetailsBase"]')

    try:
        data["Title"] = driver.find_element(By.CSS_SELECTOR, 'h1[data-cy="adPageAdTitle"]').text.strip()
    except:
        data["Title"] = "N/A"

    try:
        data["Price"] = driver.find_element(By.CSS_SELECTOR, 'strong[data-cy="adPageHeaderPrice"]').text.strip()
    except:
        data["Price"] = "N/A"

    try:
        location_element = driver.find_element(By.CSS_SELECTOR, 'div[data-sentry-component="MapLink"] a')
        data["Location"] = location_element.text.strip()
    except:
        data["Location"] = "N/A"


    main_base_container = None
    try:
        main_base_container = WebDriverWait(driver, 10).until(
            EC.presence_of_element_located(AD_DETAILS_BASE_LOCATOR)
        )
    except:
        print(f"[{ap_id}] WARNING: Could not find the structured AdDetailsBase container.")

    if main_base_container:
        detailed_data = get_detailed_fields(main_base_container)
        data.update(detailed_data)

    try:
        details_div = driver.find_element(By.CSS_SELECTOR, '[data-cy="adPageAdDescription"] span')
        data["Details"] = details_div.text.strip().replace('\n', ' | ')
    except:
        data["Details"] = "N/A"

    for field in FIELDNAMES:
        if field not in data:
            data[field] = "N/A"

    return data


def run_scraper():

    ap_nb = 1
    if not os.path.exists(IMAGE_FOLDER):
        os.makedirs(IMAGE_FOLDER)

    driver = None

    try:
        options = webdriver.FirefoxOptions()
        driver = webdriver.Firefox(options=options)
        driver.implicitly_wait(15)


        for i in range(1, 26):
            if i > 1:
                page_delay = random.uniform(8, 12)
                print(f"Pausing for {page_delay:.2f} seconds before loading page {i}...")
                time.sleep(page_delay)

            search_url = rf"{BASE_URL_STORIA}/ro/rezultate/vanzare/apartament/toata-romania?page={i}"
            print(f"\n--- Loading Page {i}: {search_url} ---")
            driver.get(search_url)
            scroll_in_increments(driver, num_steps=5, step_delay=0.5)
            LISTING_LINK_SELECTOR = 'a[data-cy="listing-item-link"]'

            listing_links = driver.find_elements(By.CSS_SELECTOR, LISTING_LINK_SELECTOR)

            final_apartment_urls = []

            for link in listing_links:
                url_str = link.get_attribute('href')

                if url_str:
                    if not url_str.startswith('http'):
                        final_apartment_urls.append(BASE_URL_STORIA + url_str)
                    else:
                        final_apartment_urls.append(url_str)

            print(f"Found {len(final_apartment_urls)} apartment links on page {i}.")

            for url in final_apartment_urls:
                if not url:
                    continue

                print(f"[{ap_nb}] Navigating to: {url}")
                driver.get(url)
                time.sleep(random.uniform(1.5, 3))

                try:
                    accept_button = WebDriverWait(driver, 5).until(

                        EC.element_to_be_clickable((By.ID, 'onetrust-accept-btn-handler'))
                    )
                    accept_button.click()
                    time.sleep(1)
                except:
                    pass

                property_data = get_property_data(driver, ap_nb)
                property_data["URL"] = url
                local_image_path = download_images(driver, IMAGE_FOLDER, ap_nb)
                property_data["Image_Path_Local"] = local_image_path
                write_data_to_csv(property_data, CSV_FILENAME, FIELDNAMES)
                ap_nb += 1
                driver.back()

                time.sleep(random.uniform(1.0, 2.0))

    except Exception as e:
        print(f"\nCRITICAL ERROR in main loop: {e}")

    finally:
        if driver:
            print("\nScraping complete. Closing browser.")
            driver.quit()


run_scraper()
