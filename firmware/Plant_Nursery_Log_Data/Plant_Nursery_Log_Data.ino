#include <LiquidCrystal.h>
#include <DHT.h>

#define DHTPIN 2
#define DHTTYPE DHT11
#define LIGHT_PIN A0
#define MOISTURE_PIN A1
#define MOISTURE_POWER 3 // The new power control pin

LiquidCrystal lcd(7, 8, 9, 10, 11, 12);
DHT dht(DHTPIN, DHTTYPE);

void setup() {
  Serial.begin(9600);
  lcd.begin(16, 2);
  dht.begin();
  
  // Configure the new power pin
  pinMode(MOISTURE_POWER, OUTPUT);
  digitalWrite(MOISTURE_POWER, LOW); // Keep sensor off by default
  
  lcd.print("Sensors Init...");
  delay(2000);
  lcd.clear();
}

void loop() {
  float h = dht.readHumidity();
  float t = dht.readTemperature();
  int light = analogRead(LIGHT_PIN);

  // --- Anti-Rust Moisture Reading ---
  digitalWrite(MOISTURE_POWER, HIGH); // Turn sensor ON
  delay(10);                          // Wait 10ms for voltage to stabilize
  int rawMoisture = analogRead(MOISTURE_PIN);
  digitalWrite(MOISTURE_POWER, LOW);  // Turn sensor OFF immediately
  // ----------------------------------

  int moisturePct = map(rawMoisture, 0, 430, 0, 100);
  moisturePct = constrain(moisturePct, 0, 100);

  if (isnan(h) || isnan(t)) {
    lcd.setCursor(0, 0);
    lcd.print("DHT11 Error!    ");
    return;
  }

  // Display on LCD
  lcd.setCursor(0, 0);
  lcd.print("T:");
  lcd.print((int)t);
  lcd.print("C H:");
  lcd.print((int)h);
  lcd.print("%   "); 

  lcd.setCursor(0, 1);
  lcd.print("L:");
  lcd.print(light);
  lcd.print(" M:");
  lcd.print(moisturePct);
  lcd.print("%      "); 

  // Send to Mac via Serial
  Serial.print(light);
  Serial.print(",");
  Serial.print(t);
  Serial.print(",");
  Serial.print(h);
  Serial.print(",");
  Serial.println(moisturePct);

  delay(10000); 
}