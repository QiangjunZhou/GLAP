#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>

#include <boost/serialization/access.hpp>
#include <boost/serialization/vector.hpp>
#include <boost/serialization/map.hpp>
#include <boost/serialization/unordered_map.hpp>
#include <boost/serialization/string.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/binary_iarchive.hpp>

#include <vector>
#include <string>
#include <map>
#include <queue>
#include <stack>
#include <set>
#include <unordered_set>
#include <unordered_map>
#include <tuple>
#include <algorithm>
#include <functional>

#include <sys/time.h>
#include <chrono>
#include <iomanip>

void print_init(std::string sf);
double timestamp();

/* Data types and functions */
namespace BI
{

    typedef uint32_t VID; // vertex id
    typedef int64_t ID;   // unique id: primary key
    using VID2IDMap = std::unordered_map<VID, ID>;
    using ID2VIDMap = std::unordered_map<ID, VID>;
    using Name2VIDMap = std::unordered_map<std::string, VID>;
    using Str2VIDMap = std::unordered_map<std::string, VID>;

    struct VIDHash
    {
        std::size_t operator()(const VID &vid) const
        {
            return std::hash<uint32_t>{}(vid);
        }
    };

    typedef int64_t Date;
    typedef int64_t DateTime;
    typedef uint32_t Year;

    typedef std::string String;
    typedef std::string LongString;
    typedef std::string Text;
    typedef int64_t IDX;

    template <typename T>
    using Vec = std::vector<T>;

    using IDVec = Vec<ID>;
    using StringVec = Vec<String>;

    inline std::string csvEscape(const std::string &value)
    {
        bool needs_quotes = false;
        for (char c : value)
        {
            if (c == ',' || c == '"' || c == '\n' || c == '\r')
            {
                needs_quotes = true;
                break;
            }
        }

        if (!needs_quotes)
        {
            return value;
        }

        std::string escaped;
        escaped.reserve(value.size() + 2);
        escaped.push_back('"');
        for (char c : value)
        {
            if (c == '"')
            {
                escaped.push_back('"');
            }
            escaped.push_back(c);
        }
        escaped.push_back('"');
        return escaped;
    }

    // define a warper for std::stoll
    inline long long
    stoID(const std::string &__str, size_t *__idx = 0, int __base = 10)
    {
        return std::stoll(__str, __idx, __base);
    }

    Date parseDate(const std::string &date);
    DateTime parseDateTime(const std::string &date);

    inline Date
    stoDate(const std::string &__str)
    {
        return parseDate(__str);
    }

    inline DateTime
    stoDateTime(const std::string &__str)
    {
        return parseDateTime(__str);
    }

    /* Date and DateTime conversion functions */

    // parseDateTime: Parse date string, return as timestamp (milliseconds)
    // Date format: 2010-08-12T06:05:58.299+00:00
    DateTime parseDateTime(const std::string &date)
    {
        // Create input string stream
        std::istringstream iss(date);

        // Parse date and time, excluding milliseconds and timezone
        std::tm tm = {};
        iss >> std::get_time(&tm, "%Y-%m-%dT%H:%M:%S");

        // Check if date and time were successfully parsed
        if (iss.fail())
        {
            throw std::invalid_argument("Invalid date format");
        }

        // Ignore the decimal point
        char separator;
        iss >> separator;
        if (separator != '.')
        {
            throw std::invalid_argument("Invalid separator after seconds");
        }

        // Read the milliseconds part
        std::string millisecondsStr;
        std::getline(iss, millisecondsStr, '+'); // Read until encountering '+' or end of string
        size_t pos = millisecondsStr.find_first_not_of("0123456789");
        if (pos != std::string::npos)
        {
            millisecondsStr.erase(pos); // Remove non-digit characters
        }

        // Convert milliseconds string to integer and handle potential overflow
        unsigned int milliseconds = 0;
        try
        {
            milliseconds = std::stoi(millisecondsStr);
            if (milliseconds > 999)
            {
                throw std::invalid_argument("Milliseconds out of range");
            }
        }
        catch (const std::invalid_argument &)
        {
            throw std::invalid_argument("Invalid milliseconds format");
        }
        catch (const std::out_of_range &)
        {
            throw std::invalid_argument("Milliseconds out of range");
        }

        // Create time point (starting from 1970-01-01 00:00:00 UTC)
        std::chrono::time_point<std::chrono::system_clock, std::chrono::duration<int64_t, std::ratio<1, 1000000>>> tp(
            std::chrono::seconds(std::mktime(&tm)) + std::chrono::milliseconds(milliseconds));

        // Convert to milliseconds since epoch
        int64_t timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count();

        return timestamp;
    }

    // formatDateTime: Convert DateTime to string
    // Format: 2010-08-12T06:05:58.299+00:00
    std::string formatDateTime(int64_t timestamp)
    {
        // Create time point (from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        // Convert to tm struct
        std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tm = *std::localtime(&t);

        // Format date and time
        std::ostringstream oss;
        oss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S");

        // Format milliseconds
        oss << "." << std::setfill('0') << std::setw(3) << (timestamp % 1000);

        // Format timezone
        oss << "+00:00";

        return oss.str();
    }

    // extractYear: Extracts the year from a timestamp
    uint32_t _extractYear(int64_t timestamp)
    {
        // Create a time point (starting from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        // Convert to tm struct
        std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tm = *std::localtime(&t);

        // Return the year
        return tm.tm_year + 1900;
    }

    // year: DateTime to year
    uint32_t year(int64_t timestamp)
    {
        return _extractYear(timestamp);
    }

    // extractMonth: DateTime to month
    uint32_t _extractMonth(int64_t timestamp)
    {
        // Create a time point (starting from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tm = *std::localtime(&t);

        return tm.tm_mon + 1;
    }

    // month: DateTime to month[1-12]
    uint32_t month(int64_t timestamp)
    {
        return _extractMonth(timestamp);
    }

    // extractDay: DateTime to day
    uint32_t _extractDay(int64_t timestamp)
    {
        // Create a time point (starting from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tm = *std::localtime(&t);

        return tm.tm_mday;
    }

    // day: DateTime to day
    uint32_t day(int64_t timestamp)
    {
        return _extractDay(timestamp);
    }

    // parseDate: Parses a date string and returns a timestamp in milliseconds
    // Date format: 2010-08-12
    Date parseDate(const std::string &date)
    {
        // Create a tm structure to store the parsed date and time
        std::tm tm = {};

        // Use istringstream to parse the string
        std::istringstream iss(date);

        // Parse the year
        iss >> std::get_time(&tm, "%Y");
        if (iss.fail())
        {
            throw std::invalid_argument("Invalid date format: year not found");
        }

        // Parse the delimiter and then the month and day
        char delim;
        iss >> delim >> std::get_time(&tm, "%m-%d");
        if (iss.fail() || delim != '-')
        {
            throw std::invalid_argument("Invalid date format: month or day not found");
        }

        // Convert the tm structure to time_t type, representing seconds since the epoch
        std::time_t t = std::mktime(&tm);

        // Convert time_t to chrono::system_clock::time_point
        auto tp = std::chrono::system_clock::from_time_t(t);

        // Convert to milliseconds since the epoch
        int64_t timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count();

        return timestamp;
    }

    // formatDate: Date to string
    // format: 2010-08-12
    std::string formatDate(int64_t timestamp)
    {
        // Create a time point (starting from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        std::time_t t = std::chrono::system_clock::to_time_t(tp);
        std::tm tm = *std::localtime(&t);

        std::ostringstream oss;
        oss << std::put_time(&tm, "%Y-%m-%d");

        return oss.str();
    }

    // DateTime+Duration(num days)
    DateTime addDays(DateTime timestamp, int numDays)
    {
        // Create a time point (starting from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        auto newTp = tp + std::chrono::hours(24 * numDays);

        DateTime newTimestamp = std::chrono::duration_cast<std::chrono::milliseconds>(newTp.time_since_epoch()).count();

        return newTimestamp;
    }

    // DateTime+Duration(num hours)
    DateTime addHours(DateTime timestamp, int numHours)
    {
        // Create a time point (starting from 1970-01-01 00:00:00 UTC)
        auto tp = std::chrono::system_clock::from_time_t(timestamp / 1000);

        auto newTp = tp + std::chrono::hours(numHours);

        DateTime newTimestamp = std::chrono::duration_cast<std::chrono::milliseconds>(newTp.time_since_epoch()).count();

        return newTimestamp;
    }

    // DurationHours(num hours)
    DateTime durationHours(int numHours)
    {
        // Convert numHours hours to milliseconds
        DateTime duration = numHours * 60 * 60 * 1000;

        return duration;
    }

    // Define enumerations
    enum OrgType
    {
        University,
        Company
    };

    enum PlaceType
    {
        Country,
        City,
        Continent
    };

    inline PlaceType
    stoPlaceType(const std::string &__str, size_t *__idx = 0, int __base = 10)
    {
        std::string str = __str;
        std::transform(str.begin(), str.end(), str.begin(), ::tolower);
        if (str == "country")
            return Country;
        else if (str == "city")
            return City;
        else if (str == "continent")
            return Continent;
        else
            throw std::invalid_argument("Invalid PlaceType: " + __str);
    }

    inline OrgType
    stoOrgType(const std::string &__str, size_t *__idx = 0, int __base = 10)
    {
        std::string str = __str;
        std::transform(str.begin(), str.end(), str.begin(), ::tolower);
        if (str == "university")
            return University;
        else if (str == "company")
            return Company;
        else
            throw std::invalid_argument("Invalid OrgType: " + __str);
    }

    /* some functions */

    /**
     * @brief Get the value associated with a key in a hash map.
     *
     * This function searches for the specified key in the given hash map and retrieves the associated value, if found.
     *
     * @tparam K The type of the key.
     * @tparam V The type of the value.
     * @param map The hash map to search in.
     * @param key The key to search for.
     * @param value The variable to store the retrieved value.
     * @return true if the key was found and the value was retrieved successfully, false otherwise.
     */
    template <typename K, typename V>
    inline __attribute__((always_inline)) bool getHashMapValue(const std::unordered_map<K, V> &map, const K &key, V &value)
    {
        auto it = map.find(key);
        if (it != map.end())
        {
            value = it->second;
            return true;
        }
        else
        {
            return false;
        }
    }

    // Split a string by a delimiter
    std::vector<std::string> split(const std::string &s, char delimiter)
    {
        std::vector<std::string> tokens;
        std::string token;
        std::istringstream tokenStream(s);
        while (std::getline(tokenStream, token, delimiter))
        {
            tokens.push_back(token);
        }
        return tokens;
    }

    // Join a vector of strings into a single string with a delimiter
    std::string join(const std::vector<std::string> &tokens, char delimiter)
    {
        std::ostringstream oss;
        for (size_t i = 0; i < tokens.size(); i++)
        {
            oss << tokens[i];
            if (i != tokens.size() - 1)
            {
                oss << delimiter;
            }
        }
        return oss.str();
    }

    /* Data structures */

    /* Attribute data pack */
    using VIDVec = std::vector<VID>;
    using IDVec = std::vector<ID>;
    typedef struct StrPack
    {
        std::vector<uint32_t> offset;
        std::string str;

        // Constructor
        StrPack()
        {
            initOffset();
        }

        // Member function to initialize the offset if it is empty
        void initOffset()
        {
            if (offset.empty())
            {
                offset.emplace_back(0);
            }
        }

        // Member function to add a string(str+=s) and
        // update the offset(offset.push_back(str.size()))
        void addStr(const std::string &s)
        {
            str += s;
            offset.emplace_back(str.size());
        }

        // Member function to get the string of a range(str[off[idx], off[idx+1])
        std::string getStr(const uint32_t &idx) const
        {
            return str.substr(offset[idx], offset[idx + 1] - offset[idx]);
        }

        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & str;
        }
    } StrPack;
    using TextPack = StrPack;

    /* Edge data pack */
    using DateVec = std::vector<Date>;
    using DateTimeVec = std::vector<DateTime>;
    /* Edge data pack
     * { offset: range[off[idx], off[idx+1]),
     *   value: vid }
     * Usage: start=off[vid], end=off[vid+1], vid=value[start, end)
     * Note: the edge pack only can be used for
     * edge which is aligned with the vertex id.
     */
    typedef struct EdgePack
    {
        std::vector<uint32_t> offset;
        std::vector<VID> value;
        // Constructor
        EdgePack()
        {
            // initialize the offset if it is empty
            if (offset.empty())
            {
                offset.push_back(0);
            }
        }
        // Member function to add some values(value.push_back(vid) for each vid)
        // and update the offset(offset.push_back(value.size()))
        // Note: if the vid is empty, then only update the offset
        void addValue(const VIDVec &vid)
        {
            value.insert(value.end(), vid.begin(), vid.end());
            offset.emplace_back(value.size());
        }
        void getValue(const VID &vid, VIDVec &v) const
        {
            VID start = offset[vid];
            VID end = offset[vid + 1];
            v.insert(v.end(), value.begin() + start, value.begin() + end);
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & value;
        }
    } EdgePack;

    /* Edge date data pack
     * { offset: range[off[idx], off[idx+1]),
     *   value: vid, creationDate }
     * Note: the edge pack only can be used for
     * edge which is aligned with the vertex id.
     */
    typedef struct EdgeDatePack : public EdgePack
    {
        DateTimeVec creationDate;
        // Member function to add some values(vids) with date(creationDate)
        // and update the offset
        // Note: if the vid is empty, then only update the offset
        void addValue(const VIDVec &vid, const DateTimeVec &date)
        {
            EdgePack::addValue(vid);
            creationDate.insert(creationDate.end(), date.begin(), date.end());
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & value;
            ar & creationDate;
        }
    } EdgeDatePack;

    typedef struct EdgeUintPack : public EdgePack
    {
        std::vector<uint32_t> valueUint;
        // Member function to add some values(vids) with uint(valueUint)
        // and update the offset
        // Note: if the vid is empty, then only update the offset
        void addValue(const VIDVec &vid, const std::vector<uint32_t> &value)
        {
            EdgePack::addValue(vid);
            valueUint.insert(valueUint.end(), value.begin(), value.end());
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & value;
            ar & valueUint;
        }
    } EdgeUintPack;

    /* Edge map data pack
     * { map: vid -> idx of offset,
     *   offset: [off[idx], off[idx+1]),
     *   value: vid }
     */
    typedef struct EdgeMap : public EdgePack
    {
        std::unordered_map<VID, VID> map;

        // Member function to add a key-value pair:
        // calculate idx (map[key] = idx of offset) and add the value
        void addMap(const VID &key, const VIDVec &value)
        {
            map[key] = offset.size() - 1;
            EdgePack::addValue(value);
        }
        // Member function to get the value(idx of off) of a vid(map[vid])
        // return true if the vid is found, otherwise return false
        // Note: if the vid(key) is not found, then the idx will not be changed
        bool getMapValue(const VID &vid, VID &idx)
        {
            return getHashMapValue(map, vid, idx);
        }
        // Overload the function to prevent misuse
        void addValue(const VIDVec &vid)
        {
            printf("[Error]Unsupported function: use addMap instead of addValue.\n");
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & value;
            ar & map;
        }
    } EdgeMap;

    /* Edge date map data pack
     * { map: vid -> idx of offset,
     *   offset: range[off[idx], off[idx+1]),
     *   value: vid, creationDate }
     */
    typedef struct EdgeDateMap : public EdgeMap
    {
        DateTimeVec creationDate;
        // Member function to add a key-value pair with date(creationDate)
        void addMap(const VID &key, const VIDVec &value, const DateTimeVec &date)
        {
            EdgeMap::addMap(key, value);
            creationDate.insert(creationDate.end(), date.begin(), date.end());
        }
    } EdgeDateMap;

    /* Range index data pack
     * { offset: get this range [off[vid], off[vid+1]) }
     * Note: the range index only can be used for
     * range queries which is aligned with the vertex id.
     */
    typedef struct RangeIndex
    {
        std::vector<VID> offset;
        // Constructor
        RangeIndex()
        {
            // initialize the offset if it is empty
            if (offset.empty())
            {
                offset.emplace_back(0);
            }
        }
        // Member function to add a value(offset.emplace_back(vid))
        void addValue(const VID &vid)
        {
            offset.emplace_back(vid);
        }
        // Member function to restart the range index with a new value(offset[0]=value)
        void restart(const VID &value)
        {
            if (offset.size() == 1)
            {
                offset[0] = value;
            }
            else
            {
                printf("Warning: restart the range index with a new value, but the offset is not empty.\n");
                offset.clear();
                offset.emplace_back(value);
            }
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
        }
    } RangeIndex;

    /* Range pair
     * { start, end } -> [start, end)
     */
    typedef struct RangePair
    {
        VID start, end;
    } RangePair;
    using RangePairVec = std::vector<RangePair>;

    typedef struct RangePairCol
    {
        VIDVec start, end;
    } RangePairCol;

    /* Range map data pack
     * { map: vid -> idx of offset,
     *   offset: range[off[idx], off[idx+1]) }
     */
    typedef struct RangeMap : public RangeIndex
    {
        std::unordered_map<VID, VID> map;
        // Member function to add a value and update the map(map[vid] = value's idx in offset)
        void addMap(const VID &vid, const VID &value)
        {
            // First update the map because it points to the start of the value range
            // for example, if the value range is [0, 3), then the map[vid] = 0 and value = [0,3]
            map[vid] = offset.size() - 1;
            addValue(value);
        }
        // Member function to get the value(idx of off) of a vid(map[vid])
        // return true if the vid is found, otherwise return false
        // Note: if the vid(key) is not found, then the idx will not be changed
        bool getMapValue(const VID &vid, VID &idx)
        {
            return getHashMapValue(map, vid, idx);
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & map;
        }
    } RangeMap;

    /* Range+num map data pack
     * { map: vid -> idx of offset,
     *   offset: range[off[idx], off[idx]+num[idx]),
     *      -> for postCmt: [o[idx], o[idx]+num[idx])
     *      -> for cmtSubCmt: [o[idx + 1], o[idx + 1]+num[idx])
     *   num: num[idx] -> count of values }
     * Usage: getRange->getMapValue, start=off[idx+is_cmt], end=start+num[idx]
     */
    typedef struct RangeNumMap : public RangeMap
    {
        std::vector<VID> num;
        // Member function to add a value, update the map(map[vid] = value's idx in offset) and add the num
        void addMap(const VID &vid, const VID &value, const VID &num)
        {
            RangeMap::addMap(vid, value);
            this->num.emplace_back(num);
        }
        // Member function to get the num of a vid(map[vid])
        // return true if the vid is found, otherwise return false
        // Note: if the vid(key) is not found, then the idx will not be changed
        bool getRange(const VID &vid, VID &start, VID &end, uint32_t is_cmt)
        {
            VID idx;
            if (getMapValue(vid, idx))
            {
                start = this->offset[idx + is_cmt];
                end = start + this->num[idx];
                return true;
            }
            return false;
        }
        template <class Archive>
        void serialize(Archive &ar, const unsigned int /* version */)
        {
            ar & offset;
            ar & map;
            ar & num;
        }
    } RangeNumMap;

    /* Range date map data pack
     * { offset: range[off[idx], off[idx+1]),
     *   map: vid -> idx of offset,
     *   creationDate }
     */
    typedef struct RangeDateMap : public RangeMap
    {
        DateTimeVec creationDate;

        // Member function to add a date(creationDate.push_back(date))
        void addDate(const DateTime &date)
        {
            creationDate.push_back(date);
        }
    } RangeDateMap;

}
